# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Order-sensitive pooling primitives fixing the JEPA-LeanLM Run 3 mean-pooling blind spot.

In Run 3 (`E_JEPAX_RUN3_TRAP_V3_{CONTROL,TREATMENT}_2026-12-16.json`, 192 unseen Lean 4 traps),
`masked_mean_pool` kept `tactic_reverse` AUROC at chance (`0.482` control, `0.493` treatment)
even when trained explicitly on reversed-tactic negatives, because unweighted mean pooling is
invariant to token/tactic permutation.

Every pooling mode here preserves the **exact** hidden dimension `(B, d)` (zero checkpoint
shape change, 100% compatible with existing `ker(V_0)` `P_0` projections and `RankMe` checks),
and works seamlessly with both NumPy arrays (torch-free CPU) and PyTorch tensors (autograd-safe
without importing `torch` unless a tensor is passed).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

ORDER_SENSITIVE_POOL_MODES: tuple[str, ...] = (
    "mean_last_hybrid",
    "last_token",
    "linear_pos_weighted",
    "sinusoidal_pos_mean",
)


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def _l2_normalize_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, eps)


def masked_mean_pool_np(hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Reference unweighted attention-masked mean pooling -> float32 `(B, d)`."""
    h = np.asarray(hidden, dtype=np.float32)
    m = np.asarray(attention_mask, dtype=np.float32)[..., None]
    denom = np.maximum(m.sum(axis=1), 1.0)
    return (h * m).sum(axis=1) / denom


def order_sensitive_pool_np(
    hidden: np.ndarray,
    attention_mask: np.ndarray,
    *,
    mode: str = "mean_last_hybrid",
    mean_weight: float = 0.4,
    last_weight: float = 0.4,
    slope_weight: float = 0.2,
) -> np.ndarray:
    """Pure-NumPy order-sensitive masked pooling preserving shape `(B, d)` (float32)."""
    if mode not in ORDER_SENSITIVE_POOL_MODES:
        raise ValueError(f"Unsupported pool mode '{mode}' (expected one of {ORDER_SENSITIVE_POOL_MODES}).")
    h = np.asarray(hidden, dtype=np.float32)
    mask = (np.asarray(attention_mask, dtype=np.float32) > 0.0).astype(np.float32)
    if h.ndim != 3 or mask.ndim != 2 or h.shape[:2] != mask.shape:
        raise ValueError(f"Shape mismatch: hidden={h.shape}, attention_mask={mask.shape}")

    bsz, seq_len, dim = h.shape
    lengths = np.maximum(mask.sum(axis=1), 1.0)
    pos = np.cumsum(mask, axis=1) * mask  # 1..L on valid tokens, 0 on padding

    if mode == "last_token":
        last_idx = np.zeros(bsz, dtype=np.int64)
        for i in range(bsz):
            nz = np.flatnonzero(mask[i] > 0.0)
            last_idx[i] = int(nz[-1]) if nz.size > 0 else 0
        return h[np.arange(bsz), last_idx, :].astype(np.float32, copy=False)

    if mode == "linear_pos_weighted":
        w = pos[..., None]
        return ((h * w).sum(axis=1) / np.maximum(w.sum(axis=1), 1.0)).astype(np.float32, copy=False)

    if mode == "sinusoidal_pos_mean":
        t = pos / lengths[:, None]  # normalized progress in (0, 1]
        half = dim // 2
        freqs = np.exp(np.arange(half, dtype=np.float32) * (-math.log(10000.0) / max(half, 1)))
        angles = (t[..., None] * 64.0) * freqs[None, None, :]
        pe = np.zeros((bsz, seq_len, dim), dtype=np.float32)
        pe[..., 0 : 2 * half : 2] = np.sin(angles)
        pe[..., 1 : 2 * half : 2] = np.cos(angles)
        return masked_mean_pool_np(h + 0.15 * pe, mask)

    # Default: mean_last_hybrid
    # Combines normalized mean (lexical/global), normalized last token (causal end-of-proof),
    # and normalized late-minus-early directional slope (flips sign under tactic reversal).
    z_mean = masked_mean_pool_np(h, mask)
    z_last = order_sensitive_pool_np(h, mask, mode="last_token")
    signed_pos = np.where(
        lengths[:, None] > 1.0,
        (2.0 * (pos - 1.0) / np.maximum(lengths[:, None] - 1.0, 1.0) - 1.0) * mask,
        np.zeros_like(mask),
    )
    slope_denom = np.maximum(np.abs(signed_pos).sum(axis=1, keepdims=True) * 0.5, 1.0)
    z_slope = (h * signed_pos[..., None]).sum(axis=1) / slope_denom
    combined = (
        float(mean_weight) * _l2_normalize_np(z_mean)
        + float(last_weight) * _l2_normalize_np(z_last)
        + float(slope_weight) * _l2_normalize_np(z_slope)
    )
    return combined.astype(np.float32, copy=False)


def order_sensitive_pool(
    hidden: Any,
    attention_mask: Any,
    *,
    mode: str = "mean_last_hybrid",
    mean_weight: float = 0.4,
    last_weight: float = 0.4,
    slope_weight: float = 0.2,
) -> Any:
    """Dispatch order-sensitive pooling to PyTorch (autograd-safe) or NumPy (torch-free)."""
    if not _is_torch_tensor(hidden):
        return order_sensitive_pool_np(
            hidden,
            attention_mask,
            mode=mode,
            mean_weight=mean_weight,
            last_weight=last_weight,
            slope_weight=slope_weight,
        )

    if mode not in ORDER_SENSITIVE_POOL_MODES:
        raise ValueError(f"Unsupported pool mode '{mode}' (expected one of {ORDER_SENSITIVE_POOL_MODES}).")

    import torch
    import torch.nn.functional as F

    h = hidden.float()
    mask = (attention_mask > 0).float()
    bsz, seq_len, dim = h.shape
    lengths = mask.sum(dim=1).clamp(min=1.0)
    pos = torch.cumsum(mask, dim=1) * mask

    def _last_tok() -> torch.Tensor:
        idx = torch.arange(seq_len, device=h.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        valid_idx = torch.where(mask > 0.0, idx, torch.zeros_like(idx))
        last_pos = valid_idx.max(dim=1).values
        return h[torch.arange(bsz, device=h.device), last_pos, :]

    if mode == "last_token":
        return _last_tok()

    if mode == "linear_pos_weighted":
        w = pos.unsqueeze(-1)
        return (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)

    if mode == "sinusoidal_pos_mean":
        t = pos / lengths.unsqueeze(1)
        half = dim // 2
        freqs = torch.exp(
            torch.arange(half, device=h.device, dtype=torch.float32) * (-math.log(10000.0) / max(half, 1))
        )
        angles = (t.unsqueeze(-1) * 64.0) * freqs.view(1, 1, -1)
        pe = torch.zeros_like(h)
        pe[..., 0 : 2 * half : 2] = torch.sin(angles)
        pe[..., 1 : 2 * half : 2] = torch.cos(angles)
        shifted = h + 0.15 * pe
        return (shifted * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(1)

    z_mean = (h * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(1)
    z_last = _last_tok()
    denom_len = (lengths - 1.0).clamp(min=1.0).unsqueeze(1)
    signed_pos = torch.where(
        lengths.unsqueeze(1) > 1.0,
        (2.0 * (pos - 1.0) / denom_len - 1.0) * mask,
        torch.zeros_like(mask),
    )
    slope_denom = (signed_pos.abs().sum(dim=1, keepdim=True) * 0.5).clamp(min=1.0)
    z_slope = (h * signed_pos.unsqueeze(-1)).sum(dim=1) / slope_denom
    return (
        float(mean_weight) * F.normalize(z_mean, dim=-1, eps=1e-8)
        + float(last_weight) * F.normalize(z_last, dim=-1, eps=1e-8)
        + float(slope_weight) * F.normalize(z_slope, dim=-1, eps=1e-8)
    )


def make_run8_pool_adapter(mode: str = "mean_last_hybrid") -> Any:
    """Return a `(h, attention_mask) -> (B, d)` drop-in replacement for Run 8 `masked_mean_pool`."""
    if mode not in ORDER_SENSITIVE_POOL_MODES:
        raise ValueError(f"Unsupported pool mode '{mode}'.")

    def _pool(h: Any, attention_mask: Any) -> Any:
        return order_sensitive_pool(h, attention_mask, mode=mode)

    return _pool


def measure_reversal_sensitivity(
    hidden: np.ndarray,
    attention_mask: np.ndarray,
    *,
    mode: str = "mean_last_hybrid",
) -> dict[str, float]:
    """Compare L2 distance under valid-token reversal: mean-pool (0.0) vs order-sensitive mode (>0)."""
    h = np.asarray(hidden, dtype=np.float32)
    mask = (np.asarray(attention_mask, dtype=np.float32) > 0.0).astype(np.float32)
    h_rev = h.copy()
    for i in range(h.shape[0]):
        nz = np.flatnonzero(mask[i] > 0.0)
        if nz.size >= 2:
            h_rev[i, nz] = h[i, nz[::-1]]

    mean_fwd = masked_mean_pool_np(h, mask)
    mean_bwd = masked_mean_pool_np(h_rev, mask)
    ord_fwd = order_sensitive_pool_np(h, mask, mode=mode)
    ord_bwd = order_sensitive_pool_np(h_rev, mask, mode=mode)

    mean_dist = float(np.linalg.norm(mean_fwd - mean_bwd, axis=-1).mean())
    ord_dist = float(np.linalg.norm(ord_fwd - ord_bwd, axis=-1).mean())
    return {
        "mean_pool_reversal_l2": mean_dist,
        "order_sensitive_reversal_l2": ord_dist,
        "mode": mode,
    }
