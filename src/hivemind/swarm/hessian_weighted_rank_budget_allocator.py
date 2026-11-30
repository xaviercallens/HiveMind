# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Adaptive Per-Layer D4 Hessian-Weighted SVD Rank & <1% OFC Bit-Budget Allocator (PILOT18).

Crystallizes the empirical ``PILOT18`` 3x-scale (196-layer ``Qwen/Qwen2.5-1.5B``)
byte-matched ablation discoveries (locked virgin vault ``ARM5``: ``-0.073691`` nats,
``74.34%`` NF4 loss recovered, PPL ``-7.104%``, ECE ``-9.06%``, ``D0 -2.80%``,
rollback ``0.0``):

- **H18-A (`<1%` OFC+Outlier FP16 vs Random-1% FP16):** Keeping ``<1%`` OFC + high-Hessian
  outlier input channels in exact FP16 at ``4.50 bpp`` recovers ``17.5%`` of NF4 quantization
  loss (``-0.016528`` nats confirm) while byte-matched Random-1% FP16 regresses (``+0.001289``).
- **H18-B (D4 Diagonal-Hessian SVD vs Unweighted SVD):** D4 diagonal-Hessian SVD Rank-16 at
  ``4.48 bpp`` recovers ``59.81%`` of NF4 loss (``-0.056365`` nats confirm, ``65.70%``
  selection) while byte-matched Unweighted SVD Rank-16 regresses (``+0.001199`` confirm).

Core Cleanroom Primitives (CPU-only, ``0 MiB`` VRAM, ``0`` gradient steps):

1. :func:`diagnose_hessian_vs_unweighted_svd_gain`:
   Computes exact Hessian-weighted residual error ``||(E_q - R) H^{1/2}||_F^2`` for both
   unweighted SVD and D4 diagonal-Hessian SVD at identical FP16 byte cost, proving strict
   Eckart-Young Hessian dominance.
2. :func:`allocate_adaptive_layer_rank_and_ofc_budget`:
   Solves marginal-gain-per-byte upper-concave-hull Lagrangian + greedy residual allocation
   of per-layer SVD ranks and ``<1%`` OFC FP16 channels across heterogeneous layers strictly
   within ``max_avg_bpp`` (default ``4.80 bpp <= 0.30x`` FP16).
3. :func:`execute_verified_budgeted_hessian_recovery`:
   Applies budgeted NF4 + D4 Hessian-SVD + ``<1%`` OFC FP16 recovery to a PyTorch model
   under ANSE ``Delta E < 0``, ``D0 <= +1.0%``, global bit budget ``<= max_avg_bpp``, exact
   ``0.0`` atomic bitwise rollback on violation, and canonical SHA-256 provenance receipts.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hivemind.swarm.folded_norm_ece_calibrator import (
    ANSE_MAXIMUM_PAIN,
    compute_token_nll_and_ece,
)
from hivemind.swarm.logit_calibration_temperature_surgeon import (
    compute_module_state_sha256,
    compute_payload_sha256,
)
from hivemind.swarm.volunteer_wsp_workunit_exporter import CANONICAL_NF4_LEVELS

ALLOCATOR_SCHEMA: str = "hivemind.hessian_weighted_rank_budget_allocator/1"
ALLOCATOR_RECEIPT_OBJECT: str = "hivemind.hessian_weighted_rank_budget_allocator_receipt"

DEFAULT_MAX_AVG_BPP: float = 4.80
DEFAULT_CANDIDATE_RANKS: tuple[int, ...] = (0, 8, 16, 32)
DEFAULT_OFC_CHANNEL_CAP_FRAC: float = 0.01
DEFAULT_HESSIAN_EPS: float = 1e-6
DEFAULT_NF4_BLOCK_SIZE: int = 64
DEFAULT_DOUBLE_QUANT_SUPERBLOCK: int = 256
DEFAULT_MAX_GENERAL_DRIFT_REL: float = 0.010
DEFAULT_MAX_DOMAIN_DRIFT_REL: float = 0.010
DEFAULT_ECE_ENERGY_WEIGHT: float = 0.25
DEFAULT_MIN_ENERGY_DROP: float = 1e-6
DEFAULT_NUM_BINS: int = 15
DEFAULT_IGNORE_INDEX: int = -100
DEFAULT_SCORE_FROM: int = 0
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_GENERAL_PREFIXES: tuple[str, ...] = ("E0_", "D0_", "general")

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_HEAD_NAME_SUFFIXES: tuple[str, ...] = ("lm_head", "head", "output", "decoder")


# ---------------------------------------------------------------------------
# 1. Validation, Configuration & Storage Accounting
# ---------------------------------------------------------------------------


def _validate_bool(value: Any, name: str) -> bool:
    """Validate that ``value`` is strictly a boolean."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _validate_int(value: Any, name: str, *, min_value: int = 0) -> int:
    """Validate an integer (excluding booleans) with lower bound ``min_value``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return int(value)


def _validate_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    """Validate a finite real number within optional inclusive/strict bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {value!r}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return out


def _validate_2d_fp_tensor(tensor: Any, name: str) -> torch.Tensor:
    """Validate a non-empty finite 2D floating-point tensor and return CPU float64 copy."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim != 2 or tensor.shape[0] == 0 or tensor.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D tensor, got shape {tuple(tensor.shape)}")
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype, got {tensor.dtype}")
    t64 = tensor.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if not bool(torch.isfinite(t64).all().item()):
        raise ValueError(f"{name} must contain only finite values")
    return t64


def _validate_1d_hessian(diag_hessian: Any, expected_dim: int, name: str = "diag_hessian") -> torch.Tensor:
    """Validate a finite non-negative 1D diagonal Hessian tensor of length ``expected_dim``."""
    if not isinstance(diag_hessian, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(diag_hessian).__name__}")
    if diag_hessian.ndim != 1 or int(diag_hessian.shape[0]) != expected_dim:
        raise ValueError(
            f"{name} must be a 1D tensor of length {expected_dim}, got shape {tuple(diag_hessian.shape)}"
        )
    if not diag_hessian.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype, got {diag_hessian.dtype}")
    h64 = diag_hessian.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if not bool(torch.isfinite(h64).all().item()):
        raise ValueError(f"{name} must contain only finite values")
    if float(h64.min().item()) < 0.0:
        raise ValueError(f"{name} must be non-negative, got min={float(h64.min().item()):.3e}")
    return h64


def _validate_candidate_ranks(candidate_ranks: Any) -> tuple[int, ...]:
    """Validate non-empty sequence of non-negative integer ranks, always including ``0``."""
    if isinstance(candidate_ranks, (str, bytes, bytearray)) or not isinstance(candidate_ranks, Sequence):
        raise TypeError("candidate_ranks must be a non-empty sequence of non-negative ints")
    if not candidate_ranks:
        raise ValueError("candidate_ranks must be non-empty")
    parsed = {_validate_int(r, f"candidate_ranks[{i}]", min_value=0) for i, r in enumerate(candidate_ranks)}
    parsed.add(0)
    return tuple(sorted(parsed))


def _validate_index_list(indices: Any, dim: int, name: str) -> list[int]:
    """Validate and deduplicate integer channel indices lying in ``[0, dim)``."""
    if isinstance(indices, torch.Tensor):
        if indices.ndim != 1 or indices.is_floating_point() or indices.dtype == torch.bool:
            raise ValueError(f"{name} tensor must be a 1D integer tensor")
        raw = indices.detach().to(device="cpu", dtype=torch.long).tolist()
    elif isinstance(indices, Sequence) and not isinstance(indices, (str, bytes, bytearray)):
        raw = [_validate_int(v, f"{name}[{i}]", min_value=0) for i, v in enumerate(indices)]
    else:
        raise TypeError(f"{name} must be a sequence or 1D integer tensor")
    out: list[int] = []
    seen: set[int] = set()
    for val in raw:
        if val < 0 or val >= dim:
            raise ValueError(f"{name} index {val} out of bounds for dim={dim}")
        if val not in seen:
            seen.add(val)
            out.append(val)
    return out


def _validate_general_prefixes(prefixes: Any) -> tuple[str, ...]:
    """Validate non-empty sequence of non-empty general-domain prefixes."""
    if isinstance(prefixes, (str, bytes, bytearray)) or not isinstance(prefixes, Sequence) or not prefixes:
        raise ValueError("general_prefixes must be a non-empty sequence of strings")
    cleaned: list[str] = []
    for idx, p in enumerate(prefixes):
        if not isinstance(p, str) or not p.strip():
            raise ValueError(f"general_prefixes[{idx}] must be a non-empty string")
        cleaned.append(p.strip())
    return tuple(cleaned)


@dataclass(frozen=True)
class HessianRankBudgetConfig:
    """Validated configuration for PILOT18 adaptive D4 Hessian-SVD + <1% OFC budget recovery."""

    max_avg_bpp: float = DEFAULT_MAX_AVG_BPP
    candidate_ranks: tuple[int, ...] = DEFAULT_CANDIDATE_RANKS
    ofc_channel_cap_frac: float = DEFAULT_OFC_CHANNEL_CAP_FRAC
    nf4_block_size: int = DEFAULT_NF4_BLOCK_SIZE
    double_quant_scales: bool = True
    hessian_eps: float = DEFAULT_HESSIAN_EPS
    max_general_drift_rel: float = DEFAULT_MAX_GENERAL_DRIFT_REL
    max_domain_drift_rel: float = DEFAULT_MAX_DOMAIN_DRIFT_REL
    ece_energy_weight: float = DEFAULT_ECE_ENERGY_WEIGHT
    min_energy_drop: float = DEFAULT_MIN_ENERGY_DROP
    require_strict_energy_drop: bool = True
    enforce_all_domain_guard: bool = True
    num_bins: int = DEFAULT_NUM_BINS
    ignore_index: int = DEFAULT_IGNORE_INDEX
    score_from: int = DEFAULT_SCORE_FROM
    batch_size: int = DEFAULT_BATCH_SIZE
    general_prefixes: tuple[str, ...] = DEFAULT_GENERAL_PREFIXES
    inplace: bool = False

    def __post_init__(self) -> None:
        _validate_float(self.max_avg_bpp, "max_avg_bpp", min_value=4.05, max_value=16.0)
        object.__setattr__(self, "candidate_ranks", _validate_candidate_ranks(self.candidate_ranks))
        _validate_float(self.ofc_channel_cap_frac, "ofc_channel_cap_frac", min_value=0.0, max_value=0.25)
        _validate_int(self.nf4_block_size, "nf4_block_size", min_value=8)
        _validate_bool(self.double_quant_scales, "double_quant_scales")
        _validate_float(self.hessian_eps, "hessian_eps", strictly_positive=True)
        _validate_float(self.max_general_drift_rel, "max_general_drift_rel", min_value=0.0, max_value=1.0)
        _validate_float(self.max_domain_drift_rel, "max_domain_drift_rel", min_value=0.0, max_value=1.0)
        _validate_float(self.ece_energy_weight, "ece_energy_weight", min_value=0.0)
        _validate_float(self.min_energy_drop, "min_energy_drop", min_value=0.0)
        _validate_bool(self.require_strict_energy_drop, "require_strict_energy_drop")
        _validate_bool(self.enforce_all_domain_guard, "enforce_all_domain_guard")
        _validate_int(self.num_bins, "num_bins", min_value=2)
        if isinstance(self.ignore_index, bool) or not isinstance(self.ignore_index, int):
            raise TypeError(f"ignore_index must be an int, got {type(self.ignore_index).__name__}")
        _validate_int(self.score_from, "score_from", min_value=0)
        _validate_int(self.batch_size, "batch_size", min_value=1)
        object.__setattr__(self, "general_prefixes", _validate_general_prefixes(self.general_prefixes))
        _validate_bool(self.inplace, "inplace")

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable dictionary representation."""
        raw = asdict(self)
        raw["candidate_ranks"] = list(self.candidate_ranks)
        raw["general_prefixes"] = list(self.general_prefixes)
        return raw


def compute_layer_storage_bytes(
    d_out: int,
    d_in: int,
    *,
    rank: int = 0,
    ofc_channel_count: int = 0,
    nf4_block_size: int = DEFAULT_NF4_BLOCK_SIZE,
    double_quant_scales: bool = True,
) -> dict[str, Any]:
    """Compute exact serialized byte cost and bits-per-parameter for NF4 + FP16 SVD + OFC overlay."""
    rows = _validate_int(d_out, "d_out", min_value=1)
    cols = _validate_int(d_in, "d_in", min_value=1)
    r_req = _validate_int(rank, "rank", min_value=0)
    ofc_k = _validate_int(ofc_channel_count, "ofc_channel_count", min_value=0)
    if ofc_k > cols:
        raise ValueError(f"ofc_channel_count ({ofc_k}) cannot exceed d_in ({cols})")
    blk = _validate_int(nf4_block_size, "nf4_block_size", min_value=8)
    dq = _validate_bool(double_quant_scales, "double_quant_scales")

    num_params = rows * cols
    nibble_bytes = (num_params + 1) // 2
    num_blocks = (num_params + blk - 1) // blk
    if dq:
        num_superblocks = (num_blocks + DEFAULT_DOUBLE_QUANT_SUPERBLOCK - 1) // DEFAULT_DOUBLE_QUANT_SUPERBLOCK
        scale_bytes = num_blocks + 4 * num_superblocks
    else:
        scale_bytes = 2 * num_blocks
    base_nf4_bytes = nibble_bytes + scale_bytes

    r_eff = min(r_req, rows, cols)
    svd_fp16_bytes = 2 * r_eff * (rows + cols)
    ofc_fp16_bytes = ofc_k * (2 * rows + 4)
    delta_bytes = svd_fp16_bytes + ofc_fp16_bytes
    total_bytes = base_nf4_bytes + delta_bytes
    bpp = (8.0 * float(total_bytes)) / float(num_params)
    return {
        "d_out": rows,
        "d_in": cols,
        "num_params": num_params,
        "effective_rank": r_eff,
        "ofc_channel_count": ofc_k,
        "base_nf4_bytes": base_nf4_bytes,
        "svd_fp16_bytes": svd_fp16_bytes,
        "ofc_fp16_bytes": ofc_fp16_bytes,
        "delta_bytes": delta_bytes,
        "total_bytes": total_bytes,
        "base_nf4_bpp": (8.0 * float(base_nf4_bytes)) / float(num_params),
        "svd_delta_bpp": (8.0 * float(svd_fp16_bytes)) / float(num_params),
        "ofc_delta_bpp": (8.0 * float(ofc_fp16_bytes)) / float(num_params),
        "bits_per_param": bpp,
        "fp16_size_ratio": bpp / 16.0,
    }


@torch.no_grad()
def quantize_weight_nf4_canonical(
    weight: torch.Tensor,
    *,
    block_size: int = DEFAULT_NF4_BLOCK_SIZE,
) -> torch.Tensor:
    """Quantize and dequantize a 2D weight tensor via canonical 16-level 4-bit NF4 blocks."""
    w64 = _validate_2d_fp_tensor(weight, "weight")
    blk = _validate_int(block_size, "block_size", min_value=8)
    orig_shape = w64.shape
    flat = w64.reshape(-1)
    n_el = int(flat.numel())
    n_blk = (n_el + blk - 1) // blk
    pad = n_blk * blk - n_el
    padded = torch.cat([flat, torch.zeros(pad, dtype=torch.float64)]) if pad > 0 else flat
    blocks = padded.reshape(n_blk, blk)

    codebook = torch.tensor(CANONICAL_NF4_LEVELS, dtype=torch.float64)
    midpoints = (0.5 * (codebook[:-1] + codebook[1:])).contiguous()
    scales = blocks.abs().amax(dim=-1, keepdim=True)
    safe_scales = torch.where(scales > 0.0, scales, torch.ones_like(scales))
    idx = torch.bucketize((blocks / safe_scales).clamp(-1.0, 1.0).contiguous(), midpoints)
    idx = torch.where(scales > 0.0, idx, torch.full_like(idx, 7))
    deq = (codebook[idx] * scales).reshape(-1)[:n_el].reshape(orig_shape)
    return deq.to(device=weight.device, dtype=weight.dtype).contiguous()


# ---------------------------------------------------------------------------
# 2. Core Diagnostic (a): D4 Diagonal-Hessian SVD vs Unweighted SVD & OFC vs Random
# ---------------------------------------------------------------------------


def _select_ofc_and_outlier_channels(
    w64: torch.Tensor,
    q64: torch.Tensor,
    h_reg: torch.Tensor,
    *,
    ofc_channel_indices: Sequence[int] | torch.Tensor = (),
    ofc_channel_cap_frac: float = DEFAULT_OFC_CHANNEL_CAP_FRAC,
) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    """Select up to ``floor(d_in * ofc_channel_cap_frac)`` OFC + high-Hessian outlier columns."""
    d_in = int(w64.shape[1])
    cap_frac = _validate_float(ofc_channel_cap_frac, "ofc_channel_cap_frac", min_value=0.0, max_value=0.25)
    k_cap = min(d_in, int(math.floor(float(d_in) * cap_frac + 1e-12)))
    explicit = _validate_index_list(ofc_channel_indices, d_in, "ofc_channel_indices")

    w_fp16_64 = w64.to(dtype=torch.float16).to(dtype=torch.float64)
    nf4_col_err = (w64 - q64).pow(2).sum(dim=0) * h_reg
    fp16_col_err = (w64 - w_fp16_64).pow(2).sum(dim=0) * h_reg
    col_gains = (nf4_col_err - fp16_col_err).clamp_min(0.0)

    if k_cap == 0:
        return [], col_gains, w_fp16_64

    explicit_sorted = sorted(explicit, key=lambda idx: (-float(col_gains[idx].item()), idx))
    chosen: list[int] = explicit_sorted[:k_cap]
    chosen_set = set(chosen)
    if len(chosen) < k_cap:
        remaining = [idx for idx in range(d_in) if idx not in chosen_set]
        remaining.sort(key=lambda idx: (-float(col_gains[idx].item()), idx))
        chosen.extend(remaining[: k_cap - len(chosen)])
    return sorted(chosen), col_gains, w_fp16_64


@torch.no_grad()
def fit_hessian_weighted_svd_residual(
    weight_fp32: torch.Tensor,
    weight_nf4: torch.Tensor,
    diag_hessian: torch.Tensor,
    *,
    rank: int = 16,
    eps: float = DEFAULT_HESSIAN_EPS,
    ofc_channel_indices: Sequence[int] | torch.Tensor = (),
    nf4_block_size: int = DEFAULT_NF4_BLOCK_SIZE,
    double_quant_scales: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Apply optional FP16 protection on ``ofc_channel_indices`` + D4 Hessian-weighted SVD residual."""
    w64 = _validate_2d_fp_tensor(weight_fp32, "weight_fp32")
    q64 = _validate_2d_fp_tensor(weight_nf4, "weight_nf4")
    if tuple(w64.shape) != tuple(q64.shape):
        raise ValueError(f"weight_nf4 shape {tuple(q64.shape)} must match weight_fp32 shape {tuple(w64.shape)}")
    d_out, d_in = int(w64.shape[0]), int(w64.shape[1])
    h64 = _validate_1d_hessian(diag_hessian, d_in)
    rank_i = _validate_int(rank, "rank", min_value=0)
    eps_f = _validate_float(eps, "eps", strictly_positive=True)
    ofc_clean = _validate_index_list(ofc_channel_indices, d_in, "ofc_channel_indices")

    h_reg = h64 + eps_f
    d_h = h_reg.sqrt()
    base_err_sq = float(((w64 - q64).pow(2) * h_reg.unsqueeze(0)).sum().item())

    base_rec = q64.clone()
    if ofc_clean:
        idx_t = torch.tensor(ofc_clean, dtype=torch.long)
        base_rec[:, idx_t] = w64[:, idx_t].to(dtype=torch.float16).to(dtype=torch.float64)

    e_post = w64 - base_rec
    post_ofc_err_sq = float((e_post.pow(2) * h_reg.unsqueeze(0)).sum().item())

    r_eff = min(rank_i, d_out, d_in)
    if r_eff > 0:
        u_m, s_v, vh_m = torch.linalg.svd(e_post * d_h.unsqueeze(0), full_matrices=False)
        k_act = min(r_eff, int(s_v.numel()))
        s_sq = s_v[:k_act].clamp_min(0.0).sqrt()
        b_64 = u_m[:, :k_act] * s_sq.unsqueeze(0)
        a_64 = (s_sq.unsqueeze(1) * vh_m[:k_act, :]) / d_h.unsqueeze(0)
        recon_64 = base_rec + (b_64 @ a_64)
    else:
        b_64 = torch.zeros((d_out, 0), dtype=torch.float64)
        a_64 = torch.zeros((0, d_in), dtype=torch.float64)
        recon_64 = base_rec

    final_err_sq = float(((w64 - recon_64).pow(2) * h_reg.unsqueeze(0)).sum().item())
    rec_frac = ((base_err_sq - final_err_sq) / base_err_sq) if base_err_sq > 0.0 else 0.0
    storage = compute_layer_storage_bytes(
        d_out,
        d_in,
        rank=r_eff,
        ofc_channel_count=len(ofc_clean),
        nf4_block_size=nf4_block_size,
        double_quant_scales=double_quant_scales,
    )
    out_dtype = weight_fp32.dtype
    out_device = weight_fp32.device
    return (
        recon_64.to(device=out_device, dtype=out_dtype).contiguous(),
        b_64.to(device=out_device, dtype=out_dtype).contiguous(),
        a_64.to(device=out_device, dtype=out_dtype).contiguous(),
        {
            "rank": rank_i,
            "effective_rank": r_eff,
            "ofc_channel_count": len(ofc_clean),
            "ofc_channel_indices": ofc_clean,
            "base_hessian_err_sq": base_err_sq,
            "post_ofc_hessian_err_sq": post_ofc_err_sq,
            "final_hessian_err_sq": final_err_sq,
            "hessian_recovery_frac": rec_frac,
            "bits_per_param": storage["bits_per_param"],
            "total_bytes": storage["total_bytes"],
        },
    )


@torch.no_grad()
def diagnose_hessian_vs_unweighted_svd_gain(
    weight_fp32: torch.Tensor,
    weight_nf4: torch.Tensor,
    diag_hessian: torch.Tensor,
    *,
    rank: int = 16,
    eps: float = DEFAULT_HESSIAN_EPS,
) -> dict[str, Any]:
    """Compare exact ``||(E_q - R) H^{1/2}||_F^2`` for unweighted SVD vs D4 Hessian SVD at matched bytes."""
    w64 = _validate_2d_fp_tensor(weight_fp32, "weight_fp32")
    q64 = _validate_2d_fp_tensor(weight_nf4, "weight_nf4")
    if tuple(w64.shape) != tuple(q64.shape):
        raise ValueError(f"weight_nf4 shape {tuple(q64.shape)} must match weight_fp32 shape {tuple(w64.shape)}")
    d_out, d_in = int(w64.shape[0]), int(w64.shape[1])
    h64 = _validate_1d_hessian(diag_hessian, d_in)
    rank_i = _validate_int(rank, "rank", min_value=0)
    eps_f = _validate_float(eps, "eps", strictly_positive=True)

    e_q = w64 - q64
    h_reg = h64 + eps_f
    d_h = h_reg.sqrt()
    r_eff = min(rank_i, d_out, d_in)

    base_hess_err_sq = float((e_q.pow(2) * h_reg.unsqueeze(0)).sum().item())
    base_fro_err_sq = float(e_q.pow(2).sum().item())

    if r_eff > 0:
        u_u, s_u, vh_u = torch.linalg.svd(e_q, full_matrices=False)
        k_u = min(r_eff, int(s_u.numel()))
        r_unw = (u_u[:, :k_u] * s_u[:k_u].unsqueeze(0)) @ vh_u[:k_u, :]

        u_h, s_h, vh_h = torch.linalg.svd(e_q * d_h.unsqueeze(0), full_matrices=False)
        k_h = min(r_eff, int(s_h.numel()))
        r_hess = ((u_h[:, :k_h] * s_h[:k_h].unsqueeze(0)) @ vh_h[:k_h, :]) / d_h.unsqueeze(0)
    else:
        r_unw = torch.zeros_like(e_q)
        r_hess = torch.zeros_like(e_q)

    diff_unw = e_q - r_unw
    diff_hess = e_q - r_hess

    unw_hess_err_sq = float((diff_unw.pow(2) * h_reg.unsqueeze(0)).sum().item())
    hess_hess_err_sq = float((diff_hess.pow(2) * h_reg.unsqueeze(0)).sum().item())
    unw_fro_err_sq = float(diff_unw.pow(2).sum().item())
    hess_fro_err_sq = float(diff_hess.pow(2).sum().item())

    unw_rec_frac = ((base_hess_err_sq - unw_hess_err_sq) / base_hess_err_sq) if base_hess_err_sq > 0.0 else 0.0
    hess_rec_frac = ((base_hess_err_sq - hess_hess_err_sq) / base_hess_err_sq) if base_hess_err_sq > 0.0 else 0.0
    tol = 1e-12 * max(1.0, base_hess_err_sq)
    hess_advantage_sq = unw_hess_err_sq - hess_hess_err_sq
    hess_gain_ratio = hess_rec_frac - unw_rec_frac
    err_ratio = (
        unw_hess_err_sq / max(hess_hess_err_sq, 1e-15 * max(1.0, base_hess_err_sq))
        if unw_hess_err_sq > 0.0
        else 1.0
    )

    storage = compute_layer_storage_bytes(d_out, d_in, rank=r_eff, ofc_channel_count=0)
    return {
        "shape": [d_out, d_in],
        "rank": rank_i,
        "effective_rank": r_eff,
        "eps": eps_f,
        "hessian_condition_ratio": float(h_reg.max().item() / max(float(h_reg.min().item()), 1e-18)),
        "base_hessian_err_sq": base_hess_err_sq,
        "unweighted_svd_hessian_err_sq": unw_hess_err_sq,
        "hessian_svd_hessian_err_sq": hess_hess_err_sq,
        "base_frobenius_err_sq": base_fro_err_sq,
        "unweighted_svd_frobenius_err_sq": unw_fro_err_sq,
        "hessian_svd_frobenius_err_sq": hess_fro_err_sq,
        "unweighted_recovery_frac": unw_rec_frac,
        "hessian_recovery_frac": hess_rec_frac,
        "hessian_advantage_err_sq": hess_advantage_sq,
        "hessian_gain_ratio": hess_gain_ratio,
        "unweighted_to_hessian_err_ratio": err_ratio,
        "hessian_dominates_unweighted": bool(hess_hess_err_sq <= unw_hess_err_sq + tol),
        "strict_hessian_dominance": bool(hess_hess_err_sq < unw_hess_err_sq - tol),
        "unweighted_regressed_in_hessian_metric": bool(unw_hess_err_sq > base_hess_err_sq + tol),
        "unweighted_svd_fp16_bytes": storage["svd_fp16_bytes"],
        "hessian_svd_fp16_bytes": storage["svd_fp16_bytes"],
        "byte_cost_matched": True,
        "base_nf4_bpp": storage["base_nf4_bpp"],
        "svd_delta_bpp": storage["svd_delta_bpp"],
        "bits_per_param": storage["bits_per_param"],
    }


@torch.no_grad()
def diagnose_ofc_vs_random_fp16_channel_gain(
    weight_fp32: torch.Tensor,
    weight_nf4: torch.Tensor,
    diag_hessian: torch.Tensor,
    *,
    ofc_channel_indices: Sequence[int] | torch.Tensor = (),
    ofc_channel_cap_frac: float = DEFAULT_OFC_CHANNEL_CAP_FRAC,
    eps: float = DEFAULT_HESSIAN_EPS,
    num_random_trials: int = 8,
    seed: int = 20265401,
) -> dict[str, Any]:
    """Compare ``<1%`` OFC+Outlier FP16 channel protection vs byte-matched Random-1% FP16 (H18-A)."""
    w64 = _validate_2d_fp_tensor(weight_fp32, "weight_fp32")
    q64 = _validate_2d_fp_tensor(weight_nf4, "weight_nf4")
    if tuple(w64.shape) != tuple(q64.shape):
        raise ValueError(f"weight_nf4 shape {tuple(q64.shape)} must match weight_fp32 shape {tuple(w64.shape)}")
    d_out, d_in = int(w64.shape[0]), int(w64.shape[1])
    h64 = _validate_1d_hessian(diag_hessian, d_in)
    eps_f = _validate_float(eps, "eps", strictly_positive=True)
    n_trials = _validate_int(num_random_trials, "num_random_trials", min_value=1)
    seed_i = _validate_int(seed, "seed", min_value=0)

    h_reg = h64 + eps_f
    base_err_sq = float(((w64 - q64).pow(2) * h_reg.unsqueeze(0)).sum().item())
    selected, col_gains, _ = _select_ofc_and_outlier_channels(
        w64,
        q64,
        h_reg,
        ofc_channel_indices=ofc_channel_indices,
        ofc_channel_cap_frac=ofc_channel_cap_frac,
    )
    k_sel = len(selected)
    ofc_gain = float(col_gains[selected].sum().item()) if k_sel > 0 else 0.0
    ofc_err_sq = max(0.0, base_err_sq - ofc_gain)
    ofc_rec_frac = (ofc_gain / base_err_sq) if base_err_sq > 0.0 else 0.0

    gen = torch.Generator(device="cpu").manual_seed(seed_i)
    rand_gains: list[float] = []
    for _ in range(n_trials):
        if k_sel > 0:
            perm = torch.randperm(d_in, generator=gen)[:k_sel]
            rand_gains.append(float(col_gains[perm].sum().item()))
        else:
            rand_gains.append(0.0)
    rand_mean_gain = sum(rand_gains) / float(len(rand_gains))
    rand_mean_err_sq = max(0.0, base_err_sq - rand_mean_gain)
    rand_mean_rec_frac = (rand_mean_gain / base_err_sq) if base_err_sq > 0.0 else 0.0

    storage = compute_layer_storage_bytes(d_out, d_in, rank=0, ofc_channel_count=k_sel)
    tol = 1e-12 * max(1.0, base_err_sq)
    return {
        "shape": [d_out, d_in],
        "selected_ofc_count": k_sel,
        "selected_ofc_frac": float(k_sel) / float(d_in),
        "selected_ofc_indices": selected,
        "base_hessian_err_sq": base_err_sq,
        "ofc_hessian_err_sq": ofc_err_sq,
        "ofc_recovery_frac": ofc_rec_frac,
        "random_mean_hessian_err_sq": rand_mean_err_sq,
        "random_mean_recovery_frac": rand_mean_rec_frac,
        "hessian_gain_ratio": ofc_rec_frac - rand_mean_rec_frac,
        "ofc_vs_random_err_reduction_ratio": (
            ofc_gain / max(rand_mean_gain, 1e-15 * max(1.0, base_err_sq)) if ofc_gain > 0.0 else 1.0
        ),
        "ofc_dominates_random": bool(ofc_err_sq < rand_mean_err_sq - tol) if k_sel > 0 else False,
        "ofc_fp16_bytes": storage["ofc_fp16_bytes"],
        "random_fp16_bytes": storage["ofc_fp16_bytes"],
        "byte_cost_matched": True,
        "bits_per_param": storage["bits_per_param"],
    }


# ---------------------------------------------------------------------------
# 3. Core Allocator (b): Adaptive Per-Layer Rank + <1% OFC Bit-Budget Solver
# ---------------------------------------------------------------------------


def _build_layer_candidate_options(
    spec: Mapping[str, Any],
    *,
    candidate_ranks: tuple[int, ...],
    ofc_channel_cap_frac: float,
    nf4_block_size: int,
    double_quant_scales: bool,
    eps: float,
) -> dict[str, Any]:
    """Profile one heterogeneous layer (tensor or analytic mode) into discrete ``(rank, ofc)`` options."""
    if not isinstance(spec, Mapping):
        raise TypeError(f"Each layer spec must be a Mapping, got {type(spec).__name__}")
    raw_name = spec.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError("Each layer spec must have a non-empty string 'name'")
    name = raw_name.strip()
    layer_imp = _validate_float(spec.get("layer_importance", 1.0), f"{name}.layer_importance", strictly_positive=True)

    if "weight_fp32" in spec:
        w64 = _validate_2d_fp_tensor(spec["weight_fp32"], f"{name}.weight_fp32")
        d_out, d_in = int(w64.shape[0]), int(w64.shape[1])
        if "weight_nf4" in spec and spec["weight_nf4"] is not None:
            q64 = _validate_2d_fp_tensor(spec["weight_nf4"], f"{name}.weight_nf4")
            if tuple(q64.shape) != (d_out, d_in):
                raise ValueError(f"{name}.weight_nf4 shape {tuple(q64.shape)} must match {(d_out, d_in)}")
        else:
            q64 = quantize_weight_nf4_canonical(w64, block_size=nf4_block_size)
        if "diag_hessian" not in spec:
            raise ValueError(f"{name} in tensor mode requires 'diag_hessian'")
        h64 = _validate_1d_hessian(spec["diag_hessian"], d_in, f"{name}.diag_hessian")
        h_reg = h64 + eps
        d_h = h_reg.sqrt()
        base_err_sq = float(((w64 - q64).pow(2) * h_reg.unsqueeze(0)).sum().item())
        ofc_all, _, w_fp16_64 = _select_ofc_and_outlier_channels(
            w64,
            q64,
            h_reg,
            ofc_channel_indices=spec.get("ofc_channel_indices", ()),
            ofc_channel_cap_frac=ofc_channel_cap_frac,
        )
        ofc_levels = [0] if not ofc_all else [0, len(ofc_all)]
        valid_ranks = sorted({min(r, d_out, d_in) for r in candidate_ranks})
        raw_options: list[dict[str, Any]] = []
        for m in ofc_levels:
            sel_idx = ofc_all[:m]
            base_rec = q64.clone()
            if sel_idx:
                idx_t = torch.tensor(sel_idx, dtype=torch.long)
                base_rec[:, idx_t] = w_fp16_64[:, idx_t]
            e_post = w64 - base_rec
            post_ofc_err = float((e_post.pow(2) * h_reg.unsqueeze(0)).sum().item())
            sv = (
                torch.linalg.svdvals(e_post * d_h.unsqueeze(0))
                if max(valid_ranks) > 0
                else torch.empty(0, dtype=torch.float64)
            )
            sv_sq_cum = torch.cumsum(sv.pow(2), dim=0)
            for r in valid_ranks:
                svd_drop = float(sv_sq_cum[min(r, int(sv_sq_cum.numel())) - 1].item()) if r > 0 and sv_sq_cum.numel() > 0 else 0.0
                res_err = max(0.0, post_ofc_err - svd_drop)
                gain = layer_imp * max(0.0, base_err_sq - res_err)
                st = compute_layer_storage_bytes(
                    d_out,
                    d_in,
                    rank=r,
                    ofc_channel_count=m,
                    nf4_block_size=nf4_block_size,
                    double_quant_scales=double_quant_scales,
                )
                raw_options.append(
                    {
                        "rank": r,
                        "ofc_count": m,
                        "ofc_indices": sel_idx,
                        "delta_bytes": st["delta_bytes"],
                        "svd_fp16_bytes": st["svd_fp16_bytes"],
                        "ofc_fp16_bytes": st["ofc_fp16_bytes"],
                        "total_bytes": st["total_bytes"],
                        "bits_per_param": st["bits_per_param"],
                        "gain": gain,
                        "residual_hessian_err_sq": res_err,
                    }
                )
    else:
        d_out = _validate_int(spec.get("d_out"), f"{name}.d_out", min_value=1)
        d_in = _validate_int(spec.get("d_in"), f"{name}.d_in", min_value=1)
        base_err_sq = _validate_float(spec.get("base_hessian_err_sq"), f"{name}.base_hessian_err_sq", min_value=0.0)
        raw_sv = spec.get("singular_values")
        if isinstance(raw_sv, torch.Tensor):
            sv_list = raw_sv.detach().to(device="cpu", dtype=torch.float64).reshape(-1).tolist()
        elif isinstance(raw_sv, Sequence) and not isinstance(raw_sv, (str, bytes, bytearray)):
            sv_list = [_validate_float(v, f"{name}.singular_values[{i}]", min_value=0.0) for i, v in enumerate(raw_sv)]
        else:
            raise TypeError(f"{name} in analytic mode requires 'singular_values' sequence or tensor")
        sv_sq = sorted([float(s) * float(s) for s in sv_list], reverse=True)

        k_cap = min(d_in, int(math.floor(float(d_in) * ofc_channel_cap_frac + 1e-12)))
        raw_ofc_gains = spec.get("ofc_col_err_reductions", ())
        ofc_gains_list = [
            _validate_float(v, f"{name}.ofc_col_err_reductions[{i}]", min_value=0.0)
            for i, v in enumerate(raw_ofc_gains)
        ]
        ofc_gains_sorted = sorted(ofc_gains_list, reverse=True)[:k_cap]
        raw_ofc_idx = _validate_index_list(spec.get("ofc_channel_indices", ()), d_in, f"{name}.ofc_channel_indices")
        ofc_idx_use = (raw_ofc_idx + [i for i in range(d_in) if i not in set(raw_ofc_idx)])[: len(ofc_gains_sorted)]

        ofc_levels = [0] if not ofc_gains_sorted else [0, len(ofc_gains_sorted)]
        valid_ranks = sorted({min(r, d_out, d_in) for r in candidate_ranks})
        raw_options = []
        for m in ofc_levels:
            ofc_drop = min(base_err_sq, sum(ofc_gains_sorted[:m]))
            rem_after_ofc = max(0.0, base_err_sq - ofc_drop)
            rem_scale = (rem_after_ofc / base_err_sq) if base_err_sq > 0.0 else 0.0
            for r in valid_ranks:
                svd_raw = sum(sv_sq[:r])
                svd_drop = min(rem_after_ofc, svd_raw * rem_scale)
                res_err = max(0.0, rem_after_ofc - svd_drop)
                gain = layer_imp * max(0.0, base_err_sq - res_err)
                st = compute_layer_storage_bytes(
                    d_out,
                    d_in,
                    rank=r,
                    ofc_channel_count=m,
                    nf4_block_size=nf4_block_size,
                    double_quant_scales=double_quant_scales,
                )
                raw_options.append(
                    {
                        "rank": r,
                        "ofc_count": m,
                        "ofc_indices": sorted(ofc_idx_use[:m]),
                        "delta_bytes": st["delta_bytes"],
                        "svd_fp16_bytes": st["svd_fp16_bytes"],
                        "ofc_fp16_bytes": st["ofc_fp16_bytes"],
                        "total_bytes": st["total_bytes"],
                        "bits_per_param": st["bits_per_param"],
                        "gain": gain,
                        "residual_hessian_err_sq": res_err,
                    }
                )

    base_st = compute_layer_storage_bytes(
        d_out,
        d_in,
        rank=0,
        ofc_channel_count=0,
        nf4_block_size=nf4_block_size,
        double_quant_scales=double_quant_scales,
    )
    # Deduplicate same delta_bytes keeping highest gain, then Pareto-prune dominated options
    by_cost: dict[int, dict[str, Any]] = {}
    for opt in raw_options:
        c = int(opt["delta_bytes"])
        prev = by_cost.get(c)
        if prev is None or float(opt["gain"]) > float(prev["gain"]):
            by_cost[c] = opt
    pareto: list[dict[str, Any]] = []
    best_gain = -1.0
    for c in sorted(by_cost.keys()):
        opt = by_cost[c]
        if c == 0 or float(opt["gain"]) > best_gain + 1e-15:
            pareto.append(opt)
            best_gain = max(best_gain, float(opt["gain"]))

    # Upper concave hull over (delta_bytes, gain) for Lagrangian-optimal marginal-gain-per-byte steps
    hull: list[dict[str, Any]] = []
    for opt in pareto:
        while len(hull) >= 2:
            p0, p1 = hull[-2], hull[-1]
            s1 = (float(p1["gain"]) - float(p0["gain"])) / float(p1["delta_bytes"] - p0["delta_bytes"])
            s2 = (float(opt["gain"]) - float(p1["gain"])) / float(opt["delta_bytes"] - p1["delta_bytes"])
            if s2 >= s1 - 1e-15:
                hull.pop()
            else:
                break
        hull.append(opt)

    rank_lookup = {int(opt["rank"]): opt for opt in raw_options if int(opt["ofc_count"]) == 0}
    return {
        "name": name,
        "d_out": d_out,
        "d_in": d_in,
        "num_params": d_out * d_in,
        "layer_importance": layer_imp,
        "base_nf4_bytes": base_st["base_nf4_bytes"],
        "base_hessian_err_sq": base_err_sq,
        "pareto": pareto,
        "hull": hull,
        "rank_lookup": rank_lookup,
    }


@torch.no_grad()
def allocate_adaptive_layer_rank_and_ofc_budget(
    layer_specs: Sequence[Mapping[str, Any]],
    *,
    max_avg_bpp: float = DEFAULT_MAX_AVG_BPP,
    candidate_ranks: Sequence[int] = DEFAULT_CANDIDATE_RANKS,
    ofc_channel_cap_frac: float = DEFAULT_OFC_CHANNEL_CAP_FRAC,
    nf4_block_size: int = DEFAULT_NF4_BLOCK_SIZE,
    double_quant_scales: bool = True,
    eps: float = DEFAULT_HESSIAN_EPS,
) -> dict[str, Any]:
    """Allocate per-layer D4 Hessian-SVD rank and ``<1%`` OFC FP16 channels strictly within ``max_avg_bpp``."""
    if isinstance(layer_specs, (str, bytes, bytearray)) or not isinstance(layer_specs, Sequence) or not layer_specs:
        raise ValueError("layer_specs must be a non-empty sequence of layer specification mappings")
    max_bpp = _validate_float(max_avg_bpp, "max_avg_bpp", min_value=4.05, max_value=16.0)
    ranks = _validate_candidate_ranks(candidate_ranks)
    cap_frac = _validate_float(ofc_channel_cap_frac, "ofc_channel_cap_frac", min_value=0.0, max_value=0.25)
    blk = _validate_int(nf4_block_size, "nf4_block_size", min_value=8)
    dq = _validate_bool(double_quant_scales, "double_quant_scales")
    eps_f = _validate_float(eps, "eps", strictly_positive=True)

    profiles: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for spec in layer_specs:
        prof = _build_layer_candidate_options(
            spec,
            candidate_ranks=ranks,
            ofc_channel_cap_frac=cap_frac,
            nf4_block_size=blk,
            double_quant_scales=dq,
            eps=eps_f,
        )
        if prof["name"] in seen_names:
            raise ValueError(f"Duplicate layer name in layer_specs: {prof['name']!r}")
        seen_names.add(prof["name"])
        profiles.append(prof)

    total_params = sum(int(p["num_params"]) for p in profiles)
    total_base_nf4_bytes = sum(int(p["base_nf4_bytes"]) for p in profiles)
    budget_cap_bytes = int(math.floor((max_bpp * float(total_params)) / 8.0 + 1e-12))
    if total_base_nf4_bytes > budget_cap_bytes:
        base_bpp = (8.0 * float(total_base_nf4_bytes)) / float(total_params)
        raise ValueError(
            f"max_avg_bpp={max_bpp:.4f} is below base NF4 footprint {base_bpp:.4f} bpp"
        )

    remaining_bytes = budget_cap_bytes - total_base_nf4_bytes
    selected: dict[str, dict[str, Any]] = {p["name"]: p["pareto"][0] for p in profiles}

    # Phase 1: Upper-concave-hull Lagrangian marginal-gain-per-byte transitions
    hull_steps: list[tuple[float, float, int, str, dict[str, Any], dict[str, Any]]] = []
    for p in profiles:
        hull = p["hull"]
        for i in range(1, len(hull)):
            prev_opt, next_opt = hull[i - 1], hull[i]
            d_bytes = int(next_opt["delta_bytes"]) - int(prev_opt["delta_bytes"])
            d_gain = float(next_opt["gain"]) - float(prev_opt["gain"])
            if d_bytes > 0 and d_gain > 0.0:
                slope = d_gain / float(d_bytes)
                hull_steps.append((-slope, -d_gain, d_bytes, p["name"], prev_opt, next_opt))
    hull_steps.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    lambda_cutoff = 0.0
    for neg_slope, _, d_bytes, lname, prev_opt, next_opt in hull_steps:
        if selected[lname] is prev_opt and d_bytes <= remaining_bytes:
            selected[lname] = next_opt
            remaining_bytes -= d_bytes
            lambda_cutoff = -neg_slope

    # Phase 2: Greedy residual fill over all Pareto-feasible single-layer upgrades
    while remaining_bytes > 0:
        best_move: tuple[float, float, int, str, dict[str, Any]] | None = None
        for p in profiles:
            lname = p["name"]
            curr = selected[lname]
            curr_b = int(curr["delta_bytes"])
            curr_g = float(curr["gain"])
            for cand in p["pareto"]:
                step_b = int(cand["delta_bytes"]) - curr_b
                step_g = float(cand["gain"]) - curr_g
                if 0 < step_b <= remaining_bytes and step_g > 1e-15:
                    slope = step_g / float(step_b)
                    key = (-slope, -step_g, step_b, lname, cand)
                    if best_move is None or key[:4] < best_move[:4]:
                        best_move = key
        if best_move is None:
            break
        _, _, step_b, lname, cand = best_move
        selected[lname] = cand
        remaining_bytes -= step_b
        lambda_cutoff = -best_move[0]

    # Matched-budget uniform-rank baseline (0 OFC)
    uni_rank = 0
    uni_bytes = total_base_nf4_bytes
    uni_res_err = sum(float(p["base_hessian_err_sq"]) for p in profiles)
    for r in ranks:
        r_bytes = 0
        r_err = 0.0
        for p in profiles:
            r_eff = min(r, int(p["d_out"]), int(p["d_in"]))
            opt_r = p["rank_lookup"][r_eff]
            r_bytes += int(opt_r["total_bytes"])
            r_err += float(opt_r["residual_hessian_err_sq"])
        if r_bytes <= budget_cap_bytes:
            uni_rank = r
            uni_bytes = r_bytes
            uni_res_err = r_err

    total_base_err = sum(float(p["base_hessian_err_sq"]) for p in profiles)
    total_res_err = 0.0
    total_svd_bytes = 0
    total_ofc_bytes = 0
    total_ofc_channels = 0
    max_ofc_frac = 0.0
    rank_hist: dict[str, int] = {}
    layer_rows: list[dict[str, Any]] = []

    for p in profiles:
        opt = selected[p["name"]]
        r_sel = int(opt["rank"])
        m_sel = int(opt["ofc_count"])
        ofc_frac = float(m_sel) / float(p["d_in"])
        max_ofc_frac = max(max_ofc_frac, ofc_frac)
        total_svd_bytes += int(opt["svd_fp16_bytes"])
        total_ofc_bytes += int(opt["ofc_fp16_bytes"])
        total_ofc_channels += m_sel
        res_err = float(opt["residual_hessian_err_sq"])
        total_res_err += res_err
        r_key = str(r_sel)
        rank_hist[r_key] = rank_hist.get(r_key, 0) + 1
        layer_base_err = float(p["base_hessian_err_sq"])
        layer_rows.append(
            {
                "name": p["name"],
                "d_out": int(p["d_out"]),
                "d_in": int(p["d_in"]),
                "num_params": int(p["num_params"]),
                "selected_rank": r_sel,
                "selected_ofc_count": m_sel,
                "selected_ofc_frac": ofc_frac,
                "selected_ofc_indices": list(opt["ofc_indices"]),
                "base_nf4_bytes": int(p["base_nf4_bytes"]),
                "svd_fp16_bytes": int(opt["svd_fp16_bytes"]),
                "ofc_fp16_bytes": int(opt["ofc_fp16_bytes"]),
                "total_bytes": int(opt["total_bytes"]),
                "bits_per_param": float(opt["bits_per_param"]),
                "base_hessian_err_sq": layer_base_err,
                "residual_hessian_err_sq": res_err,
                "recovery_frac": ((layer_base_err - res_err) / layer_base_err) if layer_base_err > 0.0 else 0.0,
            }
        )

    total_allocated_bytes = total_base_nf4_bytes + total_svd_bytes + total_ofc_bytes
    global_avg_bpp = (8.0 * float(total_allocated_bytes)) / float(total_params)
    uni_avg_bpp = (8.0 * float(uni_bytes)) / float(total_params)
    total_rec_frac = ((total_base_err - total_res_err) / total_base_err) if total_base_err > 0.0 else 0.0
    uni_rec_frac = ((total_base_err - uni_res_err) / total_base_err) if total_base_err > 0.0 else 0.0

    return {
        "num_layers": len(profiles),
        "total_params": total_params,
        "max_avg_bpp": max_bpp,
        "bits_per_param": global_avg_bpp,
        "global_avg_bpp": global_avg_bpp,
        "fp16_size_ratio": global_avg_bpp / 16.0,
        "budget_cap_bytes": budget_cap_bytes,
        "total_base_nf4_bytes": total_base_nf4_bytes,
        "total_svd_fp16_bytes": total_svd_bytes,
        "total_ofc_fp16_bytes": total_ofc_bytes,
        "total_allocated_bytes": total_allocated_bytes,
        "budget_within_limit": bool(total_allocated_bytes <= budget_cap_bytes and global_avg_bpp <= max_bpp + 1e-12),
        "max_layer_ofc_frac": max_ofc_frac,
        "ofc_cap_within_limit": bool(max_ofc_frac <= cap_frac + 1e-12),
        "total_ofc_channels_allocated": total_ofc_channels,
        "lagrangian_lambda_cutoff": lambda_cutoff,
        "total_base_hessian_err_sq": total_base_err,
        "total_residual_hessian_err_sq": total_res_err,
        "total_hessian_recovery_frac": total_rec_frac,
        "uniform_baseline_rank": uni_rank,
        "uniform_baseline_avg_bpp": uni_avg_bpp,
        "uniform_baseline_recovery_frac": uni_rec_frac,
        "adaptive_vs_uniform_gain_ratio": total_rec_frac - uni_rec_frac,
        "rank_histogram": dict(sorted(rank_hist.items(), key=lambda kv: int(kv[0]))),
        "layer_allocations": layer_rows,
    }


# ---------------------------------------------------------------------------
# 4. Core Verified Recovery Pipeline (c) & Canonical SHA-256 Receipt Verifier
# ---------------------------------------------------------------------------


def _is_general_domain(domain_id: str, general_prefixes: Sequence[str]) -> bool:
    """Return True if ``domain_id`` matches any configured general-prose prefix."""
    low = domain_id.strip().lower()
    return any(low.startswith(p.lower()) for p in general_prefixes)


def _prepare_chunks(
    chunks: Sequence[Mapping[str, Any]],
    name: str,
    *,
    score_from: int,
    general_prefixes: Sequence[str],
) -> dict[str, Any]:
    """Validate domain-labeled token chunks into deterministic CPU tensors."""
    if isinstance(chunks, (str, bytes, bytearray)) or not isinstance(chunks, Sequence) or not chunks:
        raise ValueError(f"{name} must be a non-empty sequence of chunk mappings")
    rows: list[list[int]] = []
    domains: list[str] = []
    seq_lens: set[int] = set()
    for idx, ch in enumerate(chunks):
        if not isinstance(ch, Mapping) or "ids" not in ch:
            raise ValueError(f"{name}[{idx}] must be a mapping containing 'ids'")
        raw_dom = ch.get("domain", ch.get("expert_id"))
        if not isinstance(raw_dom, str) or not raw_dom.strip():
            raise ValueError(f"{name}[{idx}] must contain a non-empty 'domain' or 'expert_id'")
        raw_ids = ch["ids"]
        if isinstance(raw_ids, torch.Tensor):
            if raw_ids.ndim != 1 or raw_ids.is_floating_point() or raw_ids.dtype == torch.bool:
                raise ValueError(f"{name}[{idx}]['ids'] tensor must be a 1D integer tensor")
            toks = [int(t) for t in raw_ids.detach().to(device="cpu", dtype=torch.long).tolist()]
        elif isinstance(raw_ids, Sequence) and not isinstance(raw_ids, (str, bytes, bytearray)):
            toks = [_validate_int(t, f"{name}[{idx}]['ids']", min_value=0) for t in raw_ids]
        else:
            raise TypeError(f"{name}[{idx}]['ids'] must be a sequence or 1D integer tensor")
        if len(toks) < 2:
            raise ValueError(f"{name}[{idx}]['ids'] must have length >= 2")
        seq_lens.add(len(toks))
        rows.append(toks)
        domains.append(raw_dom.strip())

    if len(seq_lens) != 1:
        raise ValueError(f"All {name} entries must share identical sequence lengths")
    seq_len = next(iter(seq_lens))
    start_pos = max(0, score_from - 1)
    if start_pos >= seq_len - 1:
        raise ValueError(f"Sequence length {seq_len} is too short for score_from={score_from}")

    is_gen = [_is_general_domain(d, general_prefixes) for d in domains]
    if not any(is_gen) or all(is_gen):
        raise ValueError(f"{name} must contain both general and specialist domain chunks")
    ids_2d = torch.tensor(rows, dtype=torch.long)
    targets_2d = ids_2d[:, start_pos + 1 :].contiguous()
    return {
        "ids_2d": ids_2d,
        "targets_2d": targets_2d,
        "domains": domains,
        "start_pos": start_pos,
    }


def _resolve_target_linear_modules(
    model: nn.Module,
    target_layer_names: Sequence[str] | None,
) -> dict[str, nn.Linear]:
    """Discover and validate target ``nn.Linear`` modules inside ``model``."""
    all_linears = {name: mod for name, mod in model.named_modules() if isinstance(mod, nn.Linear)}
    if not all_linears:
        raise ValueError("model must contain at least one nn.Linear layer")
    if target_layer_names is not None:
        if isinstance(target_layer_names, (str, bytes, bytearray)) or not isinstance(target_layer_names, Sequence) or not target_layer_names:
            raise ValueError("target_layer_names must be a non-empty sequence of layer names or None")
        resolved: dict[str, nn.Linear] = {}
        for lname in target_layer_names:
            if lname not in all_linears:
                raise ValueError(f"target layer {lname!r} is not an nn.Linear module in model")
            resolved[lname] = all_linears[lname]
        return resolved

    non_head = {
        name: mod
        for name, mod in all_linears.items()
        if name.split(".")[-1].lower() not in _HEAD_NAME_SUFFIXES
    }
    return non_head if non_head else all_linears


def _forward_logits(model: nn.Module, ids_batch: torch.Tensor) -> torch.Tensor:
    """Invoke ``model`` on token IDs and extract the 3D logit tensor."""
    out = model(ids_batch)
    if isinstance(out, tuple):
        out = out[0]
    elif hasattr(out, "logits"):
        out = out.logits
    if not isinstance(out, torch.Tensor) or out.ndim != 3:
        raise ValueError("model forward output must be a 3D logit tensor (batch, seq, vocab)")
    return out


@torch.no_grad()
def _evaluate_model_chunks(
    model: nn.Module,
    prep: Mapping[str, Any],
    *,
    cfg: HessianRankBudgetConfig,
) -> dict[str, Any]:
    """Evaluate per-domain NLL, macro NLL, general NLL, ECE, and per-chunk NLL deterministically on CPU."""
    ids_2d: torch.Tensor = prep["ids_2d"]
    targets_2d: torch.Tensor = prep["targets_2d"]
    domains: list[str] = prep["domains"]
    start_pos: int = int(prep["start_pos"])

    logit_chunks: list[torch.Tensor] = []
    for b0 in range(0, int(ids_2d.shape[0]), cfg.batch_size):
        batch_ids = ids_2d[b0 : b0 + cfg.batch_size]
        raw_logits = _forward_logits(model, batch_ids)
        sliced = raw_logits[:, start_pos:-1, :].detach().to(device="cpu", dtype=torch.float64)
        if not bool(torch.isfinite(sliced).all().item()):
            raise ValueError("model produced non-finite logits during evaluation")
        logit_chunks.append(sliced)

    logits_all = torch.cat(logit_chunks, dim=0)
    global_metrics = compute_token_nll_and_ece(
        logits_all,
        targets_2d,
        num_bins=cfg.num_bins,
        ignore_index=cfg.ignore_index,
    )
    tok_losses = F.cross_entropy(
        logits_all.reshape(-1, logits_all.shape[-1]),
        targets_2d.reshape(-1),
        ignore_index=cfg.ignore_index,
        reduction="none",
    ).reshape(targets_2d.shape)
    valid_mask = (targets_2d != cfg.ignore_index).to(dtype=torch.float64)
    chunk_nlls = [
        float((tok_losses[i].sum() / valid_mask[i].sum().clamp_min(1.0)).item())
        for i in range(int(targets_2d.shape[0]))
    ]
    by_dom: dict[str, list[int]] = {}
    for idx, dom in enumerate(domains):
        by_dom.setdefault(dom, []).append(idx)

    domain_nll: dict[str, float] = {}
    for dom in sorted(by_dom.keys()):
        idxs = by_dom[dom]
        dom_loss_sum = float(tok_losses[idxs].sum().item())
        dom_tok_cnt = float(valid_mask[idxs].sum().clamp_min(1.0).item())
        domain_nll[dom] = dom_loss_sum / dom_tok_cnt

    macro_nll = sum(domain_nll.values()) / float(len(domain_nll))
    gen_vals = [v for k, v in domain_nll.items() if _is_general_domain(k, cfg.general_prefixes)]
    gen_nll = sum(gen_vals) / float(len(gen_vals))
    ece_val = float(global_metrics["expected_calibration_error"])
    return {
        "nll_mean": macro_nll,
        "token_nll_mean": float(global_metrics["nll_mean"]),
        "general_nll": gen_nll,
        "ece_value": ece_val,
        "anse_energy": macro_nll + cfg.ece_energy_weight * ece_val,
        "domain_nll": domain_nll,
        "chunk_nlls": chunk_nlls,
    }


@torch.no_grad()
def _collect_diag_hessians_and_ofc_channels(
    model: nn.Module,
    target_modules: Mapping[str, nn.Linear],
    prep: Mapping[str, Any],
    *,
    cfg: HessianRankBudgetConfig,
) -> tuple[dict[str, torch.Tensor], dict[str, list[int]]]:
    """Profile per-layer input diagonal Hessians ``E[x_j^2]`` and difficulty-aligned OFC channels."""
    sum_sq: dict[str, torch.Tensor] = {
        lname: torch.zeros(int(mod.in_features), dtype=torch.float64) for lname, mod in target_modules.items()
    }
    tok_counts: dict[str, int] = {lname: 0 for lname in target_modules}
    chunk_means: dict[str, list[torch.Tensor]] = {lname: [] for lname in target_modules}
    handles: list[Any] = []

    def _make_hook(layer_name: str) -> Any:
        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            x = inputs[0].detach().to(device="cpu", dtype=torch.float64)
            flat = x.reshape(-1, x.shape[-1])
            sum_sq[layer_name] += flat.pow(2).sum(dim=0)
            tok_counts[layer_name] += int(flat.shape[0])
            chunk_means[layer_name].append(x.abs().reshape(x.shape[0], -1, x.shape[-1]).mean(dim=1))

        return _hook

    try:
        for lname, mod in target_modules.items():
            handles.append(mod.register_forward_pre_hook(_make_hook(lname)))
        cal_eval = _evaluate_model_chunks(model, prep, cfg=cfg)
    finally:
        for h in handles:
            h.remove()

    chunk_nll_t = torch.tensor(cal_eval["chunk_nlls"], dtype=torch.float64)
    nll_centered = chunk_nll_t - chunk_nll_t.mean()
    nll_norm = float(nll_centered.norm().item())

    hessians: dict[str, torch.Tensor] = {}
    ofc_map: dict[str, list[int]] = {}
    for lname, mod in target_modules.items():
        d_in = int(mod.in_features)
        cnt = max(1, tok_counts[lname])
        h_vec = (sum_sq[lname] / float(cnt)).clamp_min(0.0)
        hessians[lname] = h_vec

        k_cap = min(d_in, int(math.floor(float(d_in) * cfg.ofc_channel_cap_frac + 1e-12)))
        if k_cap == 0:
            ofc_map[lname] = []
            continue
        act_mat = torch.cat(chunk_means[lname], dim=0)
        if int(act_mat.shape[0]) == int(chunk_nll_t.numel()) and nll_norm > 1e-12:
            act_c = act_mat - act_mat.mean(dim=0, keepdim=True)
            act_n = act_c.norm(dim=0).clamp_min(1e-12)
            corr = ((act_c.T @ nll_centered).abs()) / (act_n * nll_norm)
            combined = corr * h_vec.sqrt()
        else:
            combined = h_vec
        top_idx = torch.topk(combined, k=k_cap, largest=True, sorted=True).indices.tolist()
        ofc_map[lname] = sorted(int(i) for i in top_idx)

    return hessians, ofc_map


def _snapshot_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Take an exact detached clone of every tensor in ``model.state_dict()``."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _restore_state_and_measure_diff(model: nn.Module, snapshot: Mapping[str, torch.Tensor]) -> float:
    """Restore ``snapshot`` bit-for-bit and return exact maximum absolute difference (``0.0``)."""
    model.load_state_dict({k: v.detach().clone() for k, v in snapshot.items()}, strict=True)
    max_diff = 0.0
    for k, cur in model.state_dict().items():
        ref = snapshot[k].to(device=cur.device, dtype=cur.dtype)
        diff = float((cur.detach() - ref).abs().max().item()) if cur.numel() > 0 else 0.0
        if diff > max_diff:
            max_diff = diff
    return max_diff


def verify_budgeted_hessian_recovery_receipt(receipt: Mapping[str, Any]) -> bool:
    """Independently verify schema, object tag, and canonical ``receipt_sha256``."""
    if not isinstance(receipt, Mapping):
        raise TypeError(f"receipt must be a Mapping, got {type(receipt).__name__}")
    claimed = receipt.get("receipt_sha256")
    if not isinstance(claimed, str) or not _SHA256_HEX_RE.match(claimed):
        return False
    if receipt.get("object") != ALLOCATOR_RECEIPT_OBJECT or receipt.get("schema") != ALLOCATOR_SCHEMA:
        return False
    core = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    try:
        expected = compute_payload_sha256(core)
    except (TypeError, ValueError):
        return False
    return claimed == expected


@torch.no_grad()
def execute_verified_budgeted_hessian_recovery(
    model: nn.Module,
    eval_chunks: Sequence[Mapping[str, Any]],
    *,
    fp32_reference_weights: Mapping[str, torch.Tensor] | None = None,
    target_layer_names: Sequence[str] | None = None,
    diag_hessians: Mapping[str, torch.Tensor] | None = None,
    ofc_channels_by_layer: Mapping[str, Sequence[int]] | None = None,
    calibration_chunks: Sequence[Mapping[str, Any]] | None = None,
    config: HessianRankBudgetConfig | None = None,
    candidate_weight_override: Mapping[str, torch.Tensor] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Execute budgeted D4 Hessian-SVD + ``<1%`` OFC FP16 recovery with ANSE gate & atomic rollback."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be an nn.Module, got {type(model).__name__}")
    cfg = config if config is not None else HessianRankBudgetConfig()
    if not isinstance(cfg, HessianRankBudgetConfig):
        raise TypeError(f"config must be HessianRankBudgetConfig or None, got {type(config).__name__}")

    eval_prep = _prepare_chunks(
        eval_chunks, "eval_chunks", score_from=cfg.score_from, general_prefixes=cfg.general_prefixes
    )
    cal_prep = (
        eval_prep
        if calibration_chunks is None
        else _prepare_chunks(
            calibration_chunks,
            "calibration_chunks",
            score_from=cfg.score_from,
            general_prefixes=cfg.general_prefixes,
        )
    )

    work_model = model if cfg.inplace else copy.deepcopy(model)
    target_modules = _resolve_target_linear_modules(work_model, target_layer_names)
    was_training = work_model.training
    work_model.eval()

    try:
        parent_snapshot = _snapshot_state(work_model)
        parent_sha256 = compute_module_state_sha256(work_model)
        initial_eval = _evaluate_model_chunks(work_model, eval_prep, cfg=cfg)

        fp32_weights: dict[str, torch.Tensor] = {}
        nf4_weights: dict[str, torch.Tensor] = {}

        if fp32_reference_weights is not None:
            if not isinstance(fp32_reference_weights, Mapping):
                raise TypeError("fp32_reference_weights must be a Mapping of layer names to 2D tensors")
            for lname, mod in target_modules.items():
                if lname not in fp32_reference_weights:
                    raise ValueError(f"fp32_reference_weights missing target layer {lname!r}")
                ref_w = _validate_2d_fp_tensor(fp32_reference_weights[lname], f"fp32_reference_weights[{lname!r}]")
                if tuple(ref_w.shape) != tuple(mod.weight.shape):
                    raise ValueError(
                        f"fp32_reference_weights[{lname!r}] shape {tuple(ref_w.shape)} != {tuple(mod.weight.shape)}"
                    )
                fp32_weights[lname] = ref_w.to(device=mod.weight.device, dtype=mod.weight.dtype)
                nf4_weights[lname] = mod.weight.detach().clone()
            nf4_eval = initial_eval
            for lname, mod in target_modules.items():
                mod.weight.copy_(fp32_weights[lname])
            fp32_eval = _evaluate_model_chunks(work_model, eval_prep, cfg=cfg)
            for lname, mod in target_modules.items():
                mod.weight.copy_(nf4_weights[lname])
        else:
            fp32_eval = initial_eval
            for lname, mod in target_modules.items():
                fp32_weights[lname] = mod.weight.detach().clone()
                q_w = quantize_weight_nf4_canonical(fp32_weights[lname], block_size=cfg.nf4_block_size)
                nf4_weights[lname] = q_w
                mod.weight.copy_(q_w)
            nf4_eval = _evaluate_model_chunks(work_model, eval_prep, cfg=cfg)

        auto_hessians, auto_ofc = _collect_diag_hessians_and_ofc_channels(
            work_model, target_modules, cal_prep, cfg=cfg
        )
        resolved_hessians: dict[str, torch.Tensor] = {}
        resolved_ofc: dict[str, list[int]] = {}
        for lname, mod in target_modules.items():
            d_in = int(mod.in_features)
            if diag_hessians is not None and lname in diag_hessians:
                resolved_hessians[lname] = _validate_1d_hessian(diag_hessians[lname], d_in, f"diag_hessians[{lname!r}]")
            else:
                resolved_hessians[lname] = auto_hessians[lname]
            if ofc_channels_by_layer is not None and lname in ofc_channels_by_layer:
                resolved_ofc[lname] = _validate_index_list(
                    ofc_channels_by_layer[lname], d_in, f"ofc_channels_by_layer[{lname!r}]"
                )
            else:
                resolved_ofc[lname] = auto_ofc[lname]

        ref_diag_rank = max(r for r in cfg.candidate_ranks) if max(cfg.candidate_ranks) > 0 else 0
        diag_rank_use = min(16, ref_diag_rank) if ref_diag_rank > 0 else 0
        layer_specs: list[dict[str, Any]] = []
        dominance_rows: list[dict[str, Any]] = []
        for lname in sorted(target_modules.keys()):
            layer_specs.append(
                {
                    "name": lname,
                    "weight_fp32": fp32_weights[lname],
                    "weight_nf4": nf4_weights[lname],
                    "diag_hessian": resolved_hessians[lname],
                    "ofc_channel_indices": resolved_ofc[lname],
                }
            )
            dominance_rows.append(
                {
                    "name": lname,
                    **diagnose_hessian_vs_unweighted_svd_gain(
                        fp32_weights[lname],
                        nf4_weights[lname],
                        resolved_hessians[lname],
                        rank=diag_rank_use,
                        eps=cfg.hessian_eps,
                    ),
                }
            )

        allocation = allocate_adaptive_layer_rank_and_ofc_budget(
            layer_specs,
            max_avg_bpp=cfg.max_avg_bpp,
            candidate_ranks=cfg.candidate_ranks,
            ofc_channel_cap_frac=cfg.ofc_channel_cap_frac,
            nf4_block_size=cfg.nf4_block_size,
            double_quant_scales=cfg.double_quant_scales,
            eps=cfg.hessian_eps,
        )
        alloc_by_name = {row["name"]: row for row in allocation["layer_allocations"]}

        for lname, mod in target_modules.items():
            if candidate_weight_override is not None and lname in candidate_weight_override:
                ov = _validate_2d_fp_tensor(candidate_weight_override[lname], f"candidate_weight_override[{lname!r}]")
                if tuple(ov.shape) != tuple(mod.weight.shape):
                    raise ValueError(
                        f"candidate_weight_override[{lname!r}] shape {tuple(ov.shape)} != {tuple(mod.weight.shape)}"
                    )
                mod.weight.copy_(ov.to(device=mod.weight.device, dtype=mod.weight.dtype))
            else:
                row = alloc_by_name[lname]
                w_rec, _, _, _ = fit_hessian_weighted_svd_residual(
                    fp32_weights[lname],
                    nf4_weights[lname],
                    resolved_hessians[lname],
                    rank=int(row["selected_rank"]),
                    eps=cfg.hessian_eps,
                    ofc_channel_indices=row["selected_ofc_indices"],
                    nf4_block_size=cfg.nf4_block_size,
                    double_quant_scales=cfg.double_quant_scales,
                )
                mod.weight.copy_(w_rec)

        cand_eval = _evaluate_model_chunks(work_model, eval_prep, cfg=cfg)

        nf4_nll = float(nf4_eval["nll_mean"])
        fp32_nll = float(fp32_eval["nll_mean"])
        cand_nll = float(cand_eval["nll_mean"])
        quant_gap = nf4_nll - fp32_nll
        nll_recovery_frac = ((nf4_nll - cand_nll) / quant_gap) if quant_gap > 1e-12 else 0.0

        nf4_gen = float(nf4_eval["general_nll"])
        cand_gen = float(cand_eval["general_nll"])
        general_drift_ratio = (cand_gen - nf4_gen) / max(nf4_gen, 1e-12)

        dom_drifts = {
            d: (float(cand_eval["domain_nll"][d]) - float(nf4_eval["domain_nll"][d]))
            / max(float(nf4_eval["domain_nll"][d]), 1e-12)
            for d in sorted(nf4_eval["domain_nll"].keys())
        }
        worst_domain_drift_ratio = max(dom_drifts.values())
        anse_delta_e = float(cand_eval["anse_energy"]) - float(nf4_eval["anse_energy"])

        budget_ok = bool(allocation["budget_within_limit"] and allocation["ofc_cap_within_limit"])
        general_guard_ok = bool(general_drift_ratio <= cfg.max_general_drift_rel + 1e-12)
        domain_guard_ok = bool((not cfg.enforce_all_domain_guard) or (worst_domain_drift_ratio <= cfg.max_domain_drift_rel + 1e-12))
        energy_ok = bool(
            (anse_delta_e < -cfg.min_energy_drop) if cfg.require_strict_energy_drop else (anse_delta_e <= 0.0)
        )

        rejection_reasons: list[str] = []
        if not budget_ok:
            rejection_reasons.append("bit_budget_or_ofc_cap_exceeded")
        if not general_guard_ok:
            rejection_reasons.append("general_d0_drift_exceeded")
        if not domain_guard_ok:
            rejection_reasons.append("worst_domain_drift_exceeded")
        if not energy_ok:
            rejection_reasons.append("anse_energy_not_improved")

        accepted = len(rejection_reasons) == 0
        if accepted:
            rolled_back = False
            rollback_max_abs_diff = 0.0
            final_anse_energy = float(cand_eval["anse_energy"])
            final_sha256 = compute_module_state_sha256(work_model)
        else:
            rollback_max_abs_diff = _restore_state_and_measure_diff(work_model, parent_snapshot)
            rolled_back = True
            final_anse_energy = float(ANSE_MAXIMUM_PAIN)
            final_sha256 = compute_module_state_sha256(work_model)

        mean_hessian_gain_ratio = sum(float(r["hessian_gain_ratio"]) for r in dominance_rows) / float(
            len(dominance_rows)
        )
        all_hessian_dominate = all(bool(r["hessian_dominates_unweighted"]) for r in dominance_rows)

        receipt_core: dict[str, Any] = {
            "object": ALLOCATOR_RECEIPT_OBJECT,
            "schema": ALLOCATOR_SCHEMA,
            "accepted": accepted,
            "rolled_back": rolled_back,
            "rejection_reasons": rejection_reasons,
            "rollback_max_abs_diff": rollback_max_abs_diff,
            "parent_state_sha256": parent_sha256,
            "final_state_sha256": final_sha256,
            "bits_per_param": float(allocation["global_avg_bpp"]),
            "max_avg_bpp": cfg.max_avg_bpp,
            "fp16_size_ratio": float(allocation["fp16_size_ratio"]),
            "nll_mean": cand_nll if accepted else float(initial_eval["nll_mean"]),
            "ece_value": float(cand_eval["ece_value"]) if accepted else float(initial_eval["ece_value"]),
            "fp32_nll_mean": fp32_nll,
            "nf4_baseline_nll_mean": nf4_nll,
            "candidate_nll_mean": cand_nll,
            "delta_nll_vs_nf4": cand_nll - nf4_nll,
            "nll_recovery_frac": nll_recovery_frac,
            "nf4_baseline_ece_value": float(nf4_eval["ece_value"]),
            "candidate_ece_value": float(cand_eval["ece_value"]),
            "general_drift_ratio": general_drift_ratio,
            "worst_domain_drift_ratio": worst_domain_drift_ratio,
            "per_domain_drift_ratios": dom_drifts,
            "nf4_baseline_anse_energy": float(nf4_eval["anse_energy"]),
            "candidate_anse_energy": float(cand_eval["anse_energy"]),
            "anse_delta_e": anse_delta_e,
            "anse_energy": final_anse_energy,
            "hessian_gain_ratio": mean_hessian_gain_ratio,
            "all_layers_hessian_dominate_unweighted": all_hessian_dominate,
            "config": cfg.to_dict(),
            "allocation": allocation,
            "hessian_dominance_per_layer": dominance_rows,
        }
        receipt: dict[str, Any] = {
            **receipt_core,
            "receipt_sha256": compute_payload_sha256(receipt_core),
        }
        return work_model, receipt
    finally:
        if was_training:
            work_model.train()
