# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hessian-OFC Jensen-Shannon Trust-Region and Domain-Pareto Gain Governor (NEURAL-CTRL-DYN-55).

Cleanroom CPU-only (strictly Python standard library + NumPy, ``0 MiB`` GPU VRAM,
``0.00 EUR / 0.00 USD`` non-monetary charter) closed-form control module unifying
empirical findings from ``PILOT14`` (ModernBERT-base honest single-domain ``d0 +1.03%``
regression / ``cand_nll 1.2750 > 1.2749`` veto) and ``PILOT18`` (Qwen2.5-1.5B NF4
rank-``d=4`` ``ARM5_NF4_D4_HESSIAN_OFC_JS_NORM`` locked virgin vault pass:
``dNLL = -0.073691``, ``-7.104%`` PPL, ``74.34%`` quantization recovery, ``4/4``
domains improved, ``-9.06%`` ECE):

1. :func:`compute_hessian_ofc_gain`:
   Closed-form rank-``d`` Optimal Feedback Control shrinkage factors
   ``k_i = h_i / (h_i + lambda_u)`` with strict PSD curvature validation,
   overflow-free evaluation across extreme curvature scales, spectral clipping
   into ``[0.0, 1.0]``, and effective degrees-of-freedom trace ``tr(K_ofc)``.
2. :func:`jensen_shannon_divergence_probs` and :func:`compute_js_trust_scale`:
   Numerically stable Jensen-Shannon divergence in nats bounded in ``[0.0, ln(2)]``
   and continuous trust-region damping ``min(1.0, sqrt(tau_js / max(js_div, 1e-12)))``
   preserving logit-distribution stability and ECE non-inflation.
3. :func:`evaluate_pareto_domain_gate`:
   Multi-domain Pareto dominance verifier enforcing all-domain non-regression
   (``4/4`` pass criterion as in ``PILOT18``), aggregate NLL descent, and ECE
   non-inflation while catching single-domain regressions (as in ``PILOT14``).
4. :func:`govern_low_rank_actuation`:
   Integrates rank-``d`` Hessian-OFC gain scaling, JS trust-region normalization,
   optional deterministic alpha-backtracking line search over convex interpolants,
   PPL percent delta ``(exp(dNLL) - 1) * 100``, quantization recovery ratio
   ``(nll_quant - nll_cand) / max(nll_quant - nll_fp16, eps)``, atomic zero-actuation
   veto on ``HONEST_FAIL``, and canonical SHA-256 ``GovernorDecisionReceipt``
   provenance (cleanly bridging missing external summary telemetry without touching
   pilot directories).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

GOVERNOR_SCHEMA: str = "hivemind.hessian_ofc_js_pareto_governor/1"
GOVERNOR_RECEIPT_OBJECT: str = "hivemind.hessian_ofc_js_pareto_governor_receipt"
ANSE_MAXIMUM_PAIN: float = 1e6
VERDICT_LOCKED_PASS: str = "LOCKED_PASS"
VERDICT_HONEST_FAIL: str = "HONEST_FAIL"
LN2: float = math.log(2.0)

DEFAULT_RANK_D: int = 4
DEFAULT_LAMBDA_U: float = 1.0
DEFAULT_TAU_JS: float = 0.01
DEFAULT_MAX_DOMAIN_REL_REGRESSION: float = 0.0
DEFAULT_MIN_AGG_DNLL: float = -1e-6
DEFAULT_MAX_DECE: float = 0.0
DEFAULT_BACKTRACK_ALPHAS: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25, 0.125)
DEFAULT_RECOVERY_EPS: float = 1e-12
DEFAULT_JS_EPS: float = 1e-12

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_VERDICTS: frozenset[str] = frozenset({VERDICT_LOCKED_PASS, VERDICT_HONEST_FAIL})


def _require_finite_float(value: Any, name: str) -> float:
    """Validate that ``value`` is a finite real float (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return 0.0 if out == 0.0 else out


def _require_positive_int(value: Any, name: str) -> int:
    """Validate that ``value`` is a positive integer (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {out}")
    return out


def _as_float_array(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    """Convert numeric array-like input to finite ``float64`` NumPy array."""
    raw = np.asarray(values)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise TypeError(f"{name} must contain real numbers, got dtype={raw.dtype}")
    arr = raw.astype(np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _normalize_json_value(value: Any) -> Any:
    """Recursively normalize values for canonical SHA-256 JSON serialization."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite float in receipt payload: {value!r}")
        return 0.0 if fval == 0.0 else fval
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Mapping):
        return {str(k): _normalize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_json_value(item) for item in value]
    raise TypeError(f"Unsupported receipt payload type: {type(value).__name__}")


def compute_canonical_receipt_sha256(payload: Mapping[str, Any]) -> str:
    """Compute deterministic lowercase SHA-256 hex digest over canonical JSON payload."""
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a Mapping")
    body = {str(k): _normalize_json_value(v) for k, v in payload.items() if str(k) != "receipt_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DomainEvalMetrics:
    """Immutable per-domain evaluation telemetry for Pareto dominance gating."""

    domain_id: str
    base_nll: float
    cand_nll: float
    base_ece: float = 0.0
    cand_ece: float = 0.0
    fp16_nll: float | None = None
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.domain_id, str) or not self.domain_id.strip():
            raise ValueError("domain_id must be a non-empty string")
        base_nll = _require_finite_float(self.base_nll, "base_nll")
        cand_nll = _require_finite_float(self.cand_nll, "cand_nll")
        base_ece = _require_finite_float(self.base_ece, "base_ece")
        cand_ece = _require_finite_float(self.cand_ece, "cand_ece")
        weight = _require_finite_float(self.weight, "weight")
        if base_nll <= 0.0 or cand_nll <= 0.0:
            raise ValueError("base_nll and cand_nll must be strictly positive")
        if not (0.0 <= base_ece <= 1.0) or not (0.0 <= cand_ece <= 1.0):
            raise ValueError("base_ece and cand_ece must lie in [0.0, 1.0]")
        if weight <= 0.0:
            raise ValueError("weight must be strictly positive")
        fp16_clean: float | None = None
        if self.fp16_nll is not None:
            fp16_clean = _require_finite_float(self.fp16_nll, "fp16_nll")
            if fp16_clean <= 0.0:
                raise ValueError("fp16_nll must be strictly positive when provided")
        object.__setattr__(self, "domain_id", self.domain_id.strip())
        object.__setattr__(self, "base_nll", base_nll)
        object.__setattr__(self, "cand_nll", cand_nll)
        object.__setattr__(self, "base_ece", base_ece)
        object.__setattr__(self, "cand_ece", cand_ece)
        object.__setattr__(self, "fp16_nll", fp16_clean)
        object.__setattr__(self, "weight", weight)

    @property
    def dnll(self) -> float:
        """Signed NLL change ``cand_nll - base_nll`` (negative indicates improvement)."""
        return self.cand_nll - self.base_nll

    @property
    def rel_nll_delta(self) -> float:
        """Relative NLL change ``(cand_nll - base_nll) / base_nll``."""
        return (self.cand_nll - self.base_nll) / self.base_nll

    @property
    def dece(self) -> float:
        """Signed ECE change ``cand_ece - base_ece`` (negative indicates calibration gain)."""
        return self.cand_ece - self.base_ece

    def to_dict(self) -> dict[str, Any]:
        """Serialize domain evaluation metrics into a JSON-safe dictionary."""
        return {
            "domain_id": self.domain_id,
            "base_nll": self.base_nll,
            "cand_nll": self.cand_nll,
            "dnll": self.dnll,
            "rel_nll_delta": self.rel_nll_delta,
            "base_ece": self.base_ece,
            "cand_ece": self.cand_ece,
            "dece": self.dece,
            "fp16_nll": self.fp16_nll,
            "weight": self.weight,
        }


@dataclass(frozen=True)
class HessianOFCConfig:
    """Immutable hyperparameters for Hessian-OFC, JS trust region, and Pareto gating."""

    rank_d: int = DEFAULT_RANK_D
    lambda_u: float = DEFAULT_LAMBDA_U
    tau_js: float = DEFAULT_TAU_JS
    max_domain_rel_regression: float = DEFAULT_MAX_DOMAIN_REL_REGRESSION
    min_agg_dnll: float = DEFAULT_MIN_AGG_DNLL
    max_dece: float = DEFAULT_MAX_DECE
    backtrack_alphas: tuple[float, ...] = DEFAULT_BACKTRACK_ALPHAS
    recovery_eps: float = DEFAULT_RECOVERY_EPS
    js_eps: float = DEFAULT_JS_EPS
    spectral_clip_min: float = 0.0
    spectral_clip_max: float = 1.0

    def __post_init__(self) -> None:
        rank_d = _require_positive_int(self.rank_d, "rank_d")
        lambda_u = _require_finite_float(self.lambda_u, "lambda_u")
        tau_js = _require_finite_float(self.tau_js, "tau_js")
        max_dom_reg = _require_finite_float(self.max_domain_rel_regression, "max_domain_rel_regression")
        min_agg_dnll = _require_finite_float(self.min_agg_dnll, "min_agg_dnll")
        max_dece = _require_finite_float(self.max_dece, "max_dece")
        recovery_eps = _require_finite_float(self.recovery_eps, "recovery_eps")
        js_eps = _require_finite_float(self.js_eps, "js_eps")
        clip_min = _require_finite_float(self.spectral_clip_min, "spectral_clip_min")
        clip_max = _require_finite_float(self.spectral_clip_max, "spectral_clip_max")

        if lambda_u <= 0.0:
            raise ValueError("lambda_u must be strictly positive")
        if tau_js <= 0.0:
            raise ValueError("tau_js must be strictly positive")
        if max_dom_reg < 0.0:
            raise ValueError("max_domain_rel_regression must be >= 0.0")
        if min_agg_dnll > 0.0:
            raise ValueError("min_agg_dnll must be <= 0.0 (negative NLL delta indicates improvement)")
        if max_dece < 0.0:
            raise ValueError("max_dece must be >= 0.0")
        if recovery_eps <= 0.0 or js_eps <= 0.0:
            raise ValueError("recovery_eps and js_eps must be strictly positive")
        if not (0.0 <= clip_min <= clip_max <= 1.0):
            raise ValueError("spectral_clip bounds must satisfy 0.0 <= clip_min <= clip_max <= 1.0")

        if not isinstance(self.backtrack_alphas, Sequence) or isinstance(self.backtrack_alphas, (str, bytes)):
            raise TypeError("backtrack_alphas must be a non-empty sequence of floats")
        alphas = tuple(_require_finite_float(a, "backtrack_alpha") for a in self.backtrack_alphas)
        if not alphas:
            raise ValueError("backtrack_alphas must be non-empty")
        for idx, alpha in enumerate(alphas):
            if not (0.0 < alpha <= 1.0):
                raise ValueError(f"backtrack_alphas[{idx}] must lie in (0.0, 1.0], got {alpha}")
            if idx > 0 and alpha >= alphas[idx - 1]:
                raise ValueError("backtrack_alphas must be strictly descending")

        object.__setattr__(self, "rank_d", rank_d)
        object.__setattr__(self, "lambda_u", lambda_u)
        object.__setattr__(self, "tau_js", tau_js)
        object.__setattr__(self, "max_domain_rel_regression", max_dom_reg)
        object.__setattr__(self, "min_agg_dnll", min_agg_dnll)
        object.__setattr__(self, "max_dece", max_dece)
        object.__setattr__(self, "backtrack_alphas", alphas)
        object.__setattr__(self, "recovery_eps", recovery_eps)
        object.__setattr__(self, "js_eps", js_eps)
        object.__setattr__(self, "spectral_clip_min", clip_min)
        object.__setattr__(self, "spectral_clip_max", clip_max)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a canonical JSON-safe dictionary."""
        return {
            "rank_d": self.rank_d,
            "lambda_u": self.lambda_u,
            "tau_js": self.tau_js,
            "max_domain_rel_regression": self.max_domain_rel_regression,
            "min_agg_dnll": self.min_agg_dnll,
            "max_dece": self.max_dece,
            "backtrack_alphas": list(self.backtrack_alphas),
            "recovery_eps": self.recovery_eps,
            "js_eps": self.js_eps,
            "spectral_clip_min": self.spectral_clip_min,
            "spectral_clip_max": self.spectral_clip_max,
        }


@dataclass(frozen=True)
class ParetoDomainGateResult:
    """Immutable diagnostic outcome from multi-domain Pareto dominance verification."""

    passed: bool
    domains_passed: int
    domains_total: int
    agg_base_nll: float
    agg_cand_nll: float
    agg_dnll: float
    agg_base_ece: float
    agg_cand_ece: float
    agg_dece: float
    ece_rel_delta_pct: float
    ppl_delta_pct: float
    worst_domain_id: str
    worst_domain_rel_delta: float
    per_domain_rel_deltas: tuple[tuple[str, float], ...]
    per_domain_passed: tuple[tuple[str, bool], ...]
    failing_domains: tuple[str, ...]
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize Pareto gate diagnostics into a JSON-safe dictionary."""
        return {
            "passed": self.passed,
            "domains_passed": self.domains_passed,
            "domains_total": self.domains_total,
            "agg_base_nll": self.agg_base_nll,
            "agg_cand_nll": self.agg_cand_nll,
            "agg_dnll": self.agg_dnll,
            "agg_base_ece": self.agg_base_ece,
            "agg_cand_ece": self.agg_cand_ece,
            "agg_dece": self.agg_dece,
            "ece_rel_delta_pct": self.ece_rel_delta_pct,
            "ppl_delta_pct": self.ppl_delta_pct,
            "worst_domain_id": self.worst_domain_id,
            "worst_domain_rel_delta": self.worst_domain_rel_delta,
            "per_domain_rel_deltas": {k: v for k, v in self.per_domain_rel_deltas},
            "per_domain_passed": {k: v for k, v in self.per_domain_passed},
            "failing_domains": list(self.failing_domains),
            "failure_reasons": list(self.failure_reasons),
        }


@dataclass(frozen=True)
class GovernorDecisionReceipt:
    """Immutable SHA-256 attested governance receipt for vault and summary auditability."""

    schema: str
    object_type: str
    verdict: str
    actuation_applied: bool
    arm_id: str
    vault_lock_ref: str
    summary_telemetry_bridged: bool
    rank_d: int
    lambda_u: float
    tau_js: float
    ofc_gains: tuple[float, ...]
    effective_dof_trace: float
    js_divergence_nats: float
    js_trust_scale: float
    selected_alpha: float
    backtrack_steps: int
    effective_gain_vector: tuple[float, ...]
    agg_base_nll: float
    agg_cand_nll: float
    agg_dnll: float
    ppl_delta_pct: float
    quant_recovery_ratio: float | None
    quant_recovery_pct: float | None
    agg_base_ece: float
    agg_cand_ece: float
    agg_dece: float
    ece_rel_delta_pct: float
    domains_passed: int
    domains_total: int
    worst_domain_id: str
    worst_domain_rel_delta: float
    per_domain_rel_deltas: tuple[tuple[str, float], ...]
    failing_domains: tuple[str, ...]
    failure_reasons: tuple[str, ...]
    anse_energy_proxy: float
    receipt_sha256: str

    def to_canonical_payload(self) -> dict[str, Any]:
        """Return canonical receipt payload dictionary excluding ``receipt_sha256``."""
        return {
            "schema": self.schema,
            "object_type": self.object_type,
            "verdict": self.verdict,
            "actuation_applied": self.actuation_applied,
            "arm_id": self.arm_id,
            "vault_lock_ref": self.vault_lock_ref,
            "summary_telemetry_bridged": self.summary_telemetry_bridged,
            "rank_d": self.rank_d,
            "lambda_u": self.lambda_u,
            "tau_js": self.tau_js,
            "ofc_gains": list(self.ofc_gains),
            "effective_dof_trace": self.effective_dof_trace,
            "js_divergence_nats": self.js_divergence_nats,
            "js_trust_scale": self.js_trust_scale,
            "selected_alpha": self.selected_alpha,
            "backtrack_steps": self.backtrack_steps,
            "effective_gain_vector": list(self.effective_gain_vector),
            "agg_base_nll": self.agg_base_nll,
            "agg_cand_nll": self.agg_cand_nll,
            "agg_dnll": self.agg_dnll,
            "ppl_delta_pct": self.ppl_delta_pct,
            "quant_recovery_ratio": self.quant_recovery_ratio,
            "quant_recovery_pct": self.quant_recovery_pct,
            "agg_base_ece": self.agg_base_ece,
            "agg_cand_ece": self.agg_cand_ece,
            "agg_dece": self.agg_dece,
            "ece_rel_delta_pct": self.ece_rel_delta_pct,
            "domains_passed": self.domains_passed,
            "domains_total": self.domains_total,
            "worst_domain_id": self.worst_domain_id,
            "worst_domain_rel_delta": self.worst_domain_rel_delta,
            "per_domain_rel_deltas": {k: v for k, v in self.per_domain_rel_deltas},
            "failing_domains": list(self.failing_domains),
            "failure_reasons": list(self.failure_reasons),
            "anse_energy_proxy": self.anse_energy_proxy,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return full receipt dictionary including deterministic ``receipt_sha256``."""
        payload = self.to_canonical_payload()
        payload["receipt_sha256"] = self.receipt_sha256
        return payload

    def to_canonical_json(self) -> str:
        """Serialize receipt to compact canonical JSON with sorted keys."""
        return json.dumps(
            _normalize_json_value(self.to_dict()),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )


def verify_governor_receipt_digest(receipt: GovernorDecisionReceipt | Mapping[str, Any]) -> bool:
    """Verify schema, verdict, and canonical SHA-256 integrity of a governance receipt."""
    if isinstance(receipt, GovernorDecisionReceipt):
        data: Mapping[str, Any] = receipt.to_dict()
    elif isinstance(receipt, Mapping):
        data = receipt
    else:
        raise TypeError("receipt must be a GovernorDecisionReceipt or Mapping")

    digest = data.get("receipt_sha256")
    if not isinstance(digest, str) or not _SHA256_HEX_RE.match(digest):
        return False
    if data.get("schema") != GOVERNOR_SCHEMA or data.get("object_type") != GOVERNOR_RECEIPT_OBJECT:
        return False
    if data.get("verdict") not in _VALID_VERDICTS:
        return False
    try:
        expected = compute_canonical_receipt_sha256(data)
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(expected, digest)


def compute_hessian_ofc_gain(
    hessian_diag: Sequence[float] | np.ndarray,
    lambda_u: float,
    *,
    rank_d: int | None = None,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Compute closed-form rank-``d`` Hessian-OFC gains ``h_i / (h_i + lambda_u)`` and ``tr(K_ofc)``.

    Uses scale-separated ratios (``1 / (1 + lambda_u / h_i)`` for ``h_i >= lambda_u`` and
    ``(h_i / lambda_u) / (1 + h_i / lambda_u)`` for ``0 < h_i < lambda_u``) to guarantee
    zero overflow, zero underflow-induced NaN, and exact spectral bounds in ``[clip_min, clip_max]``.
    """
    lam = _require_finite_float(lambda_u, "lambda_u")
    if lam <= 0.0:
        raise ValueError("lambda_u must be strictly positive")
    c_min = _require_finite_float(clip_min, "clip_min")
    c_max = _require_finite_float(clip_max, "clip_max")
    if not (0.0 <= c_min <= c_max <= 1.0):
        raise ValueError("clip_min and clip_max must satisfy 0.0 <= clip_min <= clip_max <= 1.0")

    h = _as_float_array(hessian_diag, "hessian_diag")
    if h.ndim != 1 or h.size < 1:
        raise ValueError("hessian_diag must be a non-empty 1D array")
    if np.any(h < 0.0):
        raise ValueError("hessian_diag must be positive semi-definite (all entries >= 0.0)")

    gains = np.zeros_like(h, dtype=np.float64)
    pos = h > 0.0
    ge_lam = pos & (h >= lam)
    lt_lam = pos & (h < lam)
    if np.any(ge_lam):
        gains[ge_lam] = 1.0 / (1.0 + (lam / h[ge_lam]))
    if np.any(lt_lam):
        ratio = h[lt_lam] / lam
        gains[lt_lam] = ratio / (1.0 + ratio)

    gains = np.clip(gains, c_min, c_max)

    if rank_d is not None:
        d_val = _require_positive_int(rank_d, "rank_d")
        if d_val > h.size:
            raise ValueError(f"rank_d ({d_val}) must not exceed len(hessian_diag) ({h.size})")
        if d_val < h.size:
            order = np.argsort(-h, kind="mergesort")
            active_mask = np.zeros(h.size, dtype=bool)
            active_mask[order[:d_val]] = True
            gains = np.where(active_mask, gains, 0.0)

    eff_dof_trace = float(np.sum(gains))
    return gains, 0.0 if eff_dof_trace == 0.0 else eff_dof_trace


def _validate_prob_simplex(probs: Sequence[float] | np.ndarray, name: str, atol: float) -> np.ndarray:
    """Validate 1D or 2D discrete probability simplexes and renormalize float drift."""
    arr = _as_float_array(probs, name)
    if arr.ndim not in (1, 2) or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D or 2D probability array")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must contain only non-negative probabilities")
    sums = np.sum(arr, axis=-1, keepdims=True)
    if not np.all(np.abs(sums - 1.0) <= atol):
        raise ValueError(f"{name} must sum to 1.0 along the last axis within atol={atol}")
    return arr / sums


def jensen_shannon_divergence_probs(
    p_base: Sequence[float] | np.ndarray,
    p_cand: Sequence[float] | np.ndarray,
    *,
    atol: float = 1e-6,
) -> float:
    """Compute numerically stable Jensen-Shannon divergence in nats bounded in ``[0.0, ln(2)]``."""
    tol = _require_finite_float(atol, "atol")
    if tol <= 0.0:
        raise ValueError("atol must be strictly positive")
    p = _validate_prob_simplex(p_base, "p_base", tol)
    q = _validate_prob_simplex(p_cand, "p_cand", tol)
    if p.shape != q.shape:
        raise ValueError(f"p_base shape {p.shape} must match p_cand shape {q.shape}")

    m = 0.5 * (p + q)
    safe_m = np.where(m > 0.0, m, 1.0)
    kl_pm = np.sum(np.where(p > 0.0, p * np.log(np.where(p > 0.0, p / safe_m, 1.0)), 0.0), axis=-1)
    kl_qm = np.sum(np.where(q > 0.0, q * np.log(np.where(q > 0.0, q / safe_m, 1.0)), 0.0), axis=-1)
    js_mean = float(np.mean(0.5 * (kl_pm + kl_qm)))
    if js_mean <= 0.0:
        return 0.0
    return float(min(js_mean, LN2))


def compute_js_trust_scale(js_div: float, tau_js: float, *, eps: float = DEFAULT_JS_EPS) -> float:
    """Compute continuous JS trust-region scale ``min(1.0, sqrt(tau_js / max(js_div, eps)))``."""
    js_val = _require_finite_float(js_div, "js_div")
    tau_val = _require_finite_float(tau_js, "tau_js")
    eps_val = _require_finite_float(eps, "eps")
    if js_val < 0.0:
        raise ValueError("js_div must be >= 0.0")
    if tau_val <= 0.0 or eps_val <= 0.0:
        raise ValueError("tau_js and eps must be strictly positive")
    return float(min(1.0, math.sqrt(tau_val / max(js_val, eps_val))))


def compute_ppl_delta_pct(dnll: float) -> float:
    """Compute exact perplexity percent delta ``(exp(dNLL) - 1) * 100``."""
    val = _require_finite_float(dnll, "dnll")
    return float(math.expm1(val) * 100.0)


def compute_quant_recovery_ratio(
    nll_quant: float,
    nll_cand: float,
    nll_fp16: float,
    *,
    eps: float = DEFAULT_RECOVERY_EPS,
) -> float:
    """Compute quantization recovery ratio ``(nll_quant - nll_cand) / max(nll_quant - nll_fp16, eps)``."""
    q_val = _require_finite_float(nll_quant, "nll_quant")
    c_val = _require_finite_float(nll_cand, "nll_cand")
    f_val = _require_finite_float(nll_fp16, "nll_fp16")
    eps_val = _require_finite_float(eps, "eps")
    if q_val <= 0.0 or c_val <= 0.0 or f_val <= 0.0 or eps_val <= 0.0:
        raise ValueError("nll_quant, nll_cand, nll_fp16, and eps must be strictly positive")
    return float((q_val - c_val) / max(q_val - f_val, eps_val))


def evaluate_pareto_domain_gate(
    domains: Sequence[DomainEvalMetrics],
    max_domain_rel_regression: float = DEFAULT_MAX_DOMAIN_REL_REGRESSION,
    min_agg_dnll: float = DEFAULT_MIN_AGG_DNLL,
    max_dece: float = DEFAULT_MAX_DECE,
) -> ParetoDomainGateResult:
    """Evaluate multi-domain Pareto dominance, aggregate NLL descent, and ECE non-inflation."""
    if not isinstance(domains, Sequence) or isinstance(domains, (str, bytes)) or len(domains) == 0:
        raise ValueError("domains must be a non-empty sequence of DomainEvalMetrics")
    max_dom_reg = _require_finite_float(max_domain_rel_regression, "max_domain_rel_regression")
    min_dnll = _require_finite_float(min_agg_dnll, "min_agg_dnll")
    max_dece_val = _require_finite_float(max_dece, "max_dece")
    if max_dom_reg < 0.0:
        raise ValueError("max_domain_rel_regression must be >= 0.0")
    if min_dnll > 0.0:
        raise ValueError("min_agg_dnll must be <= 0.0 (negative NLL delta indicates improvement)")
    if max_dece_val < 0.0:
        raise ValueError("max_dece must be >= 0.0")

    seen_ids: set[str] = set()
    validated: list[DomainEvalMetrics] = []
    for item in domains:
        if not isinstance(item, DomainEvalMetrics):
            raise TypeError(f"Expected DomainEvalMetrics, got {type(item).__name__}")
        if item.domain_id in seen_ids:
            raise ValueError(f"Duplicate domain_id in domains: {item.domain_id!r}")
        seen_ids.add(item.domain_id)
        validated.append(item)

    total_weight = sum(d.weight for d in validated)
    agg_base_nll = sum(d.weight * d.base_nll for d in validated) / total_weight
    agg_cand_nll = sum(d.weight * d.cand_nll for d in validated) / total_weight
    agg_dnll = agg_cand_nll - agg_base_nll
    agg_base_ece = sum(d.weight * d.base_ece for d in validated) / total_weight
    agg_cand_ece = sum(d.weight * d.cand_ece for d in validated) / total_weight
    agg_dece = agg_cand_ece - agg_base_ece

    if agg_base_ece > 0.0:
        ece_rel_delta_pct = (agg_dece / agg_base_ece) * 100.0
    elif agg_cand_ece == 0.0:
        ece_rel_delta_pct = 0.0
    else:
        ece_rel_delta_pct = 100.0

    ppl_delta_pct = compute_ppl_delta_pct(agg_dnll)

    per_domain_rel: list[tuple[str, float]] = []
    per_domain_ok: list[tuple[str, bool]] = []
    failing_domains: list[str] = []
    failure_reasons: list[str] = []

    worst_id = validated[0].domain_id
    worst_rel = validated[0].rel_nll_delta

    for d in validated:
        rel = d.rel_nll_delta
        dom_ok = rel <= max_dom_reg
        per_domain_rel.append((d.domain_id, 0.0 if rel == 0.0 else rel))
        per_domain_ok.append((d.domain_id, dom_ok))
        if rel > worst_rel:
            worst_rel = rel
            worst_id = d.domain_id
        if not dom_ok:
            failing_domains.append(d.domain_id)
            failure_reasons.append(
                f"domain_regression:{d.domain_id}:rel_delta={rel:+.6f}>max={max_dom_reg:.6f}"
            )

    dnll_ok = (agg_dnll < 0.0) if min_dnll == 0.0 else (agg_dnll <= min_dnll)
    if not dnll_ok:
        failure_reasons.append(
            f"agg_dnll_insufficient:agg_dnll={agg_dnll:+.6f}>threshold={min_dnll:+.6f}"
        )

    if agg_dece > max_dece_val:
        failure_reasons.append(
            f"ece_inflation:agg_dece={agg_dece:+.6f}>max={max_dece_val:+.6f}"
        )

    domains_passed = sum(1 for _, ok in per_domain_ok if ok)
    return ParetoDomainGateResult(
        passed=len(failure_reasons) == 0,
        domains_passed=domains_passed,
        domains_total=len(validated),
        agg_base_nll=agg_base_nll,
        agg_cand_nll=agg_cand_nll,
        agg_dnll=0.0 if agg_dnll == 0.0 else agg_dnll,
        agg_base_ece=agg_base_ece,
        agg_cand_ece=agg_cand_ece,
        agg_dece=0.0 if agg_dece == 0.0 else agg_dece,
        ece_rel_delta_pct=0.0 if ece_rel_delta_pct == 0.0 else ece_rel_delta_pct,
        ppl_delta_pct=0.0 if ppl_delta_pct == 0.0 else ppl_delta_pct,
        worst_domain_id=worst_id,
        worst_domain_rel_delta=0.0 if worst_rel == 0.0 else worst_rel,
        per_domain_rel_deltas=tuple(per_domain_rel),
        per_domain_passed=tuple(per_domain_ok),
        failing_domains=tuple(failing_domains),
        failure_reasons=tuple(failure_reasons),
    )


def _interpolate_domains_convex(
    domains: Sequence[DomainEvalMetrics],
    alpha: float,
) -> tuple[DomainEvalMetrics, ...]:
    """Build deterministic convex interpolant domain telemetry between base and candidate."""
    return tuple(
        DomainEvalMetrics(
            domain_id=d.domain_id,
            base_nll=d.base_nll,
            cand_nll=(1.0 - alpha) * d.base_nll + alpha * d.cand_nll,
            base_ece=d.base_ece,
            cand_ece=(1.0 - alpha) * d.base_ece + alpha * d.cand_ece,
            fp16_nll=d.fp16_nll,
            weight=d.weight,
        )
        for d in domains
    )


def _resolve_quant_recovery(
    domains: Sequence[DomainEvalMetrics],
    gate: ParetoDomainGateResult,
    nll_fp16_ref: float | None,
    eps: float,
) -> tuple[float | None, float | None]:
    """Compute optional quantization recovery ratio & percent from explicit or per-domain FP16 NLL."""
    if nll_fp16_ref is not None:
        fp16_nll = _require_finite_float(nll_fp16_ref, "nll_fp16_ref")
        if fp16_nll <= 0.0:
            raise ValueError("nll_fp16_ref must be strictly positive")
    elif all(d.fp16_nll is not None for d in domains):
        total_w = sum(d.weight for d in domains)
        fp16_nll = sum(d.weight * float(d.fp16_nll) for d in domains if d.fp16_nll is not None) / total_w
    else:
        return None, None
    ratio = compute_quant_recovery_ratio(gate.agg_base_nll, gate.agg_cand_nll, fp16_nll, eps=eps)
    return ratio, ratio * 100.0


def govern_low_rank_actuation(
    raw_low_rank_delta: Sequence[float] | np.ndarray,
    hessian_diag: Sequence[float] | np.ndarray,
    p_base: Sequence[float] | np.ndarray,
    p_cand: Sequence[float] | np.ndarray,
    domains: Sequence[DomainEvalMetrics],
    config: HessianOFCConfig | None = None,
    *,
    arm_id: str = "HESSIAN_OFC_JS_PARETO",
    vault_lock_ref: str = "",
    summary_telemetry_bridged: bool = False,
    nll_fp16_ref: float | None = None,
    alpha_evaluator: Callable[[float, np.ndarray], tuple[Sequence[DomainEvalMetrics], np.ndarray]] | None = None,
    enable_backtracking: bool = False,
) -> tuple[np.ndarray, GovernorDecisionReceipt]:
    """Govern low-rank weight actuation with Hessian-OFC, JS trust-region, and Pareto veto.

    Returns ``(actuated_delta, receipt)``. On ``HONEST_FAIL``, ``actuated_delta`` is
    atomically zeroed (exact zero-actuation veto), ``selected_alpha == 0.0``, and
    ``anse_energy_proxy == ANSE_MAXIMUM_PAIN`` (``1e6``).
    """
    if config is None:
        cfg = HessianOFCConfig()
    elif isinstance(config, HessianOFCConfig):
        cfg = config
    else:
        raise TypeError(f"config must be HessianOFCConfig or None, got {type(config).__name__}")

    if not isinstance(arm_id, str) or not arm_id.strip():
        raise ValueError("arm_id must be a non-empty string")
    if not isinstance(vault_lock_ref, str):
        raise TypeError("vault_lock_ref must be a string")

    raw_delta = _as_float_array(raw_low_rank_delta, "raw_low_rank_delta")
    if raw_delta.ndim != 1 or raw_delta.size < 1:
        raise ValueError("raw_low_rank_delta must be a non-empty 1D array")

    ofc_gains, eff_dof_trace = compute_hessian_ofc_gain(
        hessian_diag,
        cfg.lambda_u,
        rank_d=cfg.rank_d,
        clip_min=cfg.spectral_clip_min,
        clip_max=cfg.spectral_clip_max,
    )
    if raw_delta.shape != ofc_gains.shape:
        raise ValueError(
            f"raw_low_rank_delta shape {raw_delta.shape} must match hessian_diag shape {ofc_gains.shape}"
        )

    p_base_arr = _validate_prob_simplex(p_base, "p_base", 1e-6)
    p_cand_arr = _validate_prob_simplex(p_cand, "p_cand", 1e-6)
    if p_base_arr.shape != p_cand_arr.shape:
        raise ValueError(f"p_base shape {p_base_arr.shape} must match p_cand shape {p_cand_arr.shape}")

    initial_js = jensen_shannon_divergence_probs(p_base_arr, p_cand_arr)
    initial_scale = compute_js_trust_scale(initial_js, cfg.tau_js, eps=cfg.js_eps)
    initial_gate = evaluate_pareto_domain_gate(
        domains,
        max_domain_rel_regression=cfg.max_domain_rel_regression,
        min_agg_dnll=cfg.min_agg_dnll,
        max_dece=cfg.max_dece,
    )

    use_backtracking = enable_backtracking or (alpha_evaluator is not None)
    final_domains: tuple[DomainEvalMetrics, ...] = tuple(domains)
    final_gate = initial_gate
    final_js = initial_js
    final_scale = initial_scale
    selected_alpha = 1.0
    backtrack_steps = 0
    extra_failures: list[str] = []

    if use_backtracking:
        found_alpha = False
        for step_idx, alpha in enumerate(cfg.backtrack_alphas):
            backtrack_steps = step_idx
            trial_gains = alpha * initial_scale * ofc_gains
            trial_delta = raw_delta * trial_gains
            if alpha_evaluator is not None:
                cand_domains_seq, cand_probs = alpha_evaluator(alpha, trial_delta)
                cand_domains = tuple(cand_domains_seq)
                js_alpha = jensen_shannon_divergence_probs(p_base_arr, cand_probs)
            else:
                cand_domains = _interpolate_domains_convex(domains, alpha)
                p_alpha = (1.0 - alpha) * p_base_arr + alpha * p_cand_arr
                js_alpha = jensen_shannon_divergence_probs(p_base_arr, p_alpha)

            scale_alpha = compute_js_trust_scale(js_alpha, cfg.tau_js, eps=cfg.js_eps)
            gate_alpha = evaluate_pareto_domain_gate(
                cand_domains,
                max_domain_rel_regression=cfg.max_domain_rel_regression,
                min_agg_dnll=cfg.min_agg_dnll,
                max_dece=cfg.max_dece,
            )
            final_domains = cand_domains
            final_gate = gate_alpha
            final_js = js_alpha
            final_scale = scale_alpha
            selected_alpha = alpha
            if gate_alpha.passed and js_alpha <= cfg.tau_js:
                found_alpha = True
                break

        if not found_alpha and final_js > cfg.tau_js:
            extra_failures.append(
                f"js_trust_region_exceeded:js={final_js:.6f}>tau_js={cfg.tau_js:.6f}"
            )

    all_failures = final_gate.failure_reasons + tuple(extra_failures)
    passed = len(all_failures) == 0

    quant_ratio, quant_pct = _resolve_quant_recovery(
        final_domains,
        final_gate,
        nll_fp16_ref=nll_fp16_ref,
        eps=cfg.recovery_eps,
    )

    if passed:
        verdict = VERDICT_LOCKED_PASS
        actuation_applied = True
        effective_gains = selected_alpha * final_scale * ofc_gains
        actuated_delta = raw_delta * effective_gains
        anse_energy_proxy = final_gate.agg_dnll
    else:
        verdict = VERDICT_HONEST_FAIL
        actuation_applied = False
        selected_alpha = 0.0
        effective_gains = np.zeros_like(ofc_gains, dtype=np.float64)
        actuated_delta = np.zeros_like(raw_delta, dtype=np.float64)
        anse_energy_proxy = ANSE_MAXIMUM_PAIN

    receipt_fields: dict[str, Any] = {
        "schema": GOVERNOR_SCHEMA,
        "object_type": GOVERNOR_RECEIPT_OBJECT,
        "verdict": verdict,
        "actuation_applied": actuation_applied,
        "arm_id": arm_id.strip(),
        "vault_lock_ref": vault_lock_ref,
        "summary_telemetry_bridged": bool(summary_telemetry_bridged),
        "rank_d": cfg.rank_d,
        "lambda_u": cfg.lambda_u,
        "tau_js": cfg.tau_js,
        "ofc_gains": tuple(float(g) for g in ofc_gains),
        "effective_dof_trace": eff_dof_trace,
        "js_divergence_nats": final_js,
        "js_trust_scale": final_scale,
        "selected_alpha": selected_alpha,
        "backtrack_steps": backtrack_steps,
        "effective_gain_vector": tuple(float(g) for g in effective_gains),
        "agg_base_nll": final_gate.agg_base_nll,
        "agg_cand_nll": final_gate.agg_cand_nll,
        "agg_dnll": final_gate.agg_dnll,
        "ppl_delta_pct": final_gate.ppl_delta_pct,
        "quant_recovery_ratio": quant_ratio,
        "quant_recovery_pct": quant_pct,
        "agg_base_ece": final_gate.agg_base_ece,
        "agg_cand_ece": final_gate.agg_cand_ece,
        "agg_dece": final_gate.agg_dece,
        "ece_rel_delta_pct": final_gate.ece_rel_delta_pct,
        "domains_passed": final_gate.domains_passed,
        "domains_total": final_gate.domains_total,
        "worst_domain_id": final_gate.worst_domain_id,
        "worst_domain_rel_delta": final_gate.worst_domain_rel_delta,
        "per_domain_rel_deltas": final_gate.per_domain_rel_deltas,
        "failing_domains": final_gate.failing_domains,
        "failure_reasons": all_failures,
        "anse_energy_proxy": anse_energy_proxy,
    }
    digest = compute_canonical_receipt_sha256(
        {
            **receipt_fields,
            "ofc_gains": list(receipt_fields["ofc_gains"]),
            "effective_gain_vector": list(receipt_fields["effective_gain_vector"]),
            "per_domain_rel_deltas": {k: v for k, v in final_gate.per_domain_rel_deltas},
            "failing_domains": list(final_gate.failing_domains),
            "failure_reasons": list(all_failures),
        }
    )
    receipt = GovernorDecisionReceipt(**receipt_fields, receipt_sha256=digest)
    return actuated_delta, receipt


__all__ = [
    "ANSE_MAXIMUM_PAIN",
    "DEFAULT_BACKTRACK_ALPHAS",
    "DEFAULT_JS_EPS",
    "DEFAULT_LAMBDA_U",
    "DEFAULT_MAX_DECE",
    "DEFAULT_MAX_DOMAIN_REL_REGRESSION",
    "DEFAULT_MIN_AGG_DNLL",
    "DEFAULT_RANK_D",
    "DEFAULT_RECOVERY_EPS",
    "DEFAULT_TAU_JS",
    "GOVERNOR_RECEIPT_OBJECT",
    "GOVERNOR_SCHEMA",
    "LN2",
    "VERDICT_HONEST_FAIL",
    "VERDICT_LOCKED_PASS",
    "DomainEvalMetrics",
    "GovernorDecisionReceipt",
    "HessianOFCConfig",
    "ParetoDomainGateResult",
    "compute_canonical_receipt_sha256",
    "compute_hessian_ofc_gain",
    "compute_js_trust_scale",
    "compute_ppl_delta_pct",
    "compute_quant_recovery_ratio",
    "evaluate_pareto_domain_gate",
    "govern_low_rank_actuation",
    "jensen_shannon_divergence_probs",
    "verify_governor_receipt_digest",
]
