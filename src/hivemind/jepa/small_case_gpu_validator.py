#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Gated Small-Case Validation Suite for Consumer RTX 2070 (8 GB) + Tesla T4 (16 GB).

Implements CHALLENGE-X4 Week-1/2 hardware validation primitives:
  - Enforces the T4 availability embargo (`2026-12-10T00:00:00Z`) and live
    external-PID / >= 11,500 MiB free-VRAM contention guard before any T4 work.
  - Configures Turing SM 7.5 precision safely (FP16 autocast + FP32 master P_0 LoRA;
    never bfloat16 on SM 7.5 RTX 2070 / T4).
  - Trains small (~40 MB-class architecture) P_0-projected specialist bricks with
    pre-normalization O(D) SIGReg, measures RankMe and ||B A P_0 V_0^T||_F < 1e-5,
    and verifies cross-GPU Theorem-T23 / TSV-M / Sparse Top-1 fusion on CPU.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import subprocess
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hivemind.jepa.reachy_mini_jepa import sigreg_prenorm_epps_pulley_loss

T4_DEFAULT_EMBARGO_UNTIL_UTC: str = "2026-12-10T00:00:00Z"
VALID_GPU_ROLES: frozenset[str] = frozenset({"cpu-dry-run", "rtx2070-8gb", "t4-16gb"})


def query_nvidia_smi_snapshot() -> dict[str, Any]:
    """Read-only `nvidia-smi` telemetry probe without allocating CUDA context."""
    try:
        mem_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        apps_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        first = [p.strip() for p in mem_out.splitlines()[0].split(",")]
        pids = [int(ln.strip()) for ln in apps_out.splitlines() if ln.strip().isdigit()]
        return {
            "available": True,
            "gpu_name": first[0],
            "used_mib": int(float(first[1])),
            "free_mib": int(float(first[2])),
            "external_pids": pids,
        }
    except Exception:
        return {
            "available": False,
            "gpu_name": "none",
            "used_mib": 0,
            "free_mib": 0,
            "external_pids": [],
        }


def select_turing_safe_amp_dtype(major_cc: int, minor_cc: int) -> dict[str, str]:
    """Return Turing SM 7.5 safe precision policy (FP16 + FP32 master adapters)."""
    if (major_cc, minor_cc) >= (8, 0):
        return {"autocast_dtype": "bfloat16", "master_adapter_dtype": "float32"}
    return {"autocast_dtype": "float16", "master_adapter_dtype": "float32"}


def check_gpu_execution_gate(
    role: str,
    *,
    now_utc: datetime | None = None,
    unlock_t4: bool = False,
    min_t4_free_mib: int = 11500,
    max_rtx2070_budget_mib: int = 6144,
    gpu_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify hardware readiness and refuse T4 usage during embargo or external contention."""
    if role not in VALID_GPU_ROLES:
        raise ValueError(f"Unsupported role {role!r}; expected one of {sorted(VALID_GPU_ROLES)}")

    now_dt = now_utc or datetime.now(timezone.utc)
    if role == "cpu-dry-run":
        return {
            "role": role,
            "allowed": True,
            "device": "cpu",
            "precision_policy": {"autocast_dtype": "float32", "master_adapter_dtype": "float32"},
            "checked_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    snap = gpu_snapshot if gpu_snapshot is not None else query_nvidia_smi_snapshot()
    if role == "t4-16gb":
        embargo_dt = datetime.fromisoformat(T4_DEFAULT_EMBARGO_UNTIL_UTC.replace("Z", "+00:00"))
        if now_dt < embargo_dt and not unlock_t4:
            raise RuntimeError(
                f"Tesla T4 embargo active until {T4_DEFAULT_EMBARGO_UNTIL_UTC}; pass --unlock-t4 once free."
            )
        if not snap.get("available"):
            raise RuntimeError("Tesla T4 requested but nvidia-smi reported no available GPU.")
        if snap.get("external_pids"):
            raise RuntimeError(
                f"Tesla T4 busy with external PID(s) {snap['external_pids']}; refusing to contend for VRAM."
            )
        if int(snap.get("free_mib", 0)) < min_t4_free_mib:
            raise RuntimeError(
                f"Tesla T4 free VRAM {snap.get('free_mib', 0)} MiB < required {min_t4_free_mib} MiB."
            )
        return {
            "role": role,
            "allowed": True,
            "device": "cuda",
            "precision_policy": select_turing_safe_amp_dtype(7, 5),
            "free_mib": int(snap["free_mib"]),
            "checked_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    # Consumer RTX 2070 8 GB role (<= 6,656 MiB WDDM ceiling)
    if max_rtx2070_budget_mib > 6656:
        raise ValueError(f"RTX 2070 WDDM ceiling exceeded: {max_rtx2070_budget_mib} > 6656 MiB")
    if not snap.get("available"):
        raise RuntimeError("RTX 2070 requested but nvidia-smi reported no available GPU.")
    if int(snap.get("free_mib", 0)) < 2048:
        raise RuntimeError(f"RTX 2070 free VRAM {snap.get('free_mib', 0)} MiB < 2048 MiB minimum.")
    return {
        "role": role,
        "allowed": True,
        "device": "cuda",
        "precision_policy": select_turing_safe_amp_dtype(7, 5),
        "vram_cap_mib": max_rtx2070_budget_mib,
        "free_mib": int(snap["free_mib"]),
        "checked_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _compute_rankme_and_dead(z: torch.Tensor) -> tuple[float, float]:
    zc = z - z.mean(dim=0, keepdim=True)
    _, s, _ = torch.linalg.svd(zc, full_matrices=False)
    s2 = s * s
    p = s2 / s2.sum().clamp_min(1e-12)
    rankme = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())
    dead_pct = 100.0 * float((z.std(dim=0, unbiased=False) < 1e-2).float().mean().item())
    return rankme, dead_pct


def run_small_case_specialist_brick(
    role: str,
    domain: str,
    *,
    device: str = "cpu",
    steps: int = 32,
    batch_size: int = 24,
    d_model: int = 128,
    rank: int = 8,
    seed: int = 42,
    v0_shared: torch.Tensor | None = None,
    amp_dtype: str | None = None,
    sigreg_weight: float = 0.08,
    eval_samples: int = 128,
) -> dict[str, Any]:
    """Train a compact P_0-projected specialist brick with pre-norm SIGReg and measure gates."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    if amp_dtype is None:
        if is_cuda:
            major_cc, minor_cc = torch.cuda.get_device_capability(dev)
            effective_amp_dtype = select_turing_safe_amp_dtype(major_cc, minor_cc)["autocast_dtype"]
        else:
            effective_amp_dtype = "float32"
    else:
        effective_amp_dtype = str(amp_dtype).strip().lower()
    if effective_amp_dtype not in ("float16", "bfloat16", "float32"):
        raise ValueError(f"Unsupported amp_dtype {amp_dtype!r}; expected float16, bfloat16, or float32")

    use_autocast = is_cuda and effective_amp_dtype in ("float16", "bfloat16")
    autocast_torch_dtype = torch.float16 if effective_amp_dtype == "float16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(is_cuda and effective_amp_dtype == "float16"))

    # Shared frozen calibration basis V_0 (16 orthonormal axes) and base trunk W0
    if v0_shared is None:
        g_v0 = torch.Generator().manual_seed(101)
        raw_v = torch.randn(16, d_model, generator=g_v0)
        q_v, _ = torch.linalg.qr(raw_v.T, mode="reduced")
        v0 = q_v.T.contiguous().to(dev)
    else:
        v0 = v0_shared.to(dev)

    p0 = torch.eye(d_model, device=dev) - (v0.T @ v0)
    g_w0 = torch.Generator().manual_seed(202)
    w0 = (torch.randn(d_model, d_model, generator=g_w0) * (1.0 / math.sqrt(d_model))).to(dev)

    # Domain target perturbation purely inside ker(V_0), spectrally balanced with W0 so
    # the rank-r task signal is strong without crushing full-manifold RankMe effective dimension.
    dom_seed = 303 if "rtx2070" in domain else 404
    g_dom = torch.Generator().manual_seed(dom_seed)
    pert_scale = 0.35 / math.sqrt(float(max(rank, 1)))
    true_u = torch.randn(d_model, rank, generator=g_dom).to(dev) * pert_scale
    true_v = torch.randn(rank, d_model, generator=g_dom).to(dev) * pert_scale
    true_delta = (true_u @ true_v) @ p0

    # Trainable low-rank P_0 adapter (always kept in FP32 master precision)
    lora_a = nn.Parameter((torch.randn(rank, d_model, generator=g_dom) * 0.02).to(dev))
    lora_b = nn.Parameter(torch.zeros(d_model, rank, device=dev))
    opt = torch.optim.AdamW([lora_a, lora_b], lr=3.5e-2, weight_decay=1e-4)

    # Domain probes projected onto ker(V_0) + clean prose probes in span(V_0)
    x_train = (torch.from_numpy(rng.normal(0.0, 1.0, size=(batch_size * 4, d_model)).astype(np.float32)) @ p0.cpu()).to(dev)
    y_train = x_train @ (w0 + true_delta).T
    n_eval = max(int(eval_samples), 64)
    x_eval = (torch.from_numpy(rng.normal(0.0, 1.0, size=(n_eval, d_model)).astype(np.float32)) @ p0.cpu()).to(dev)
    y_eval = x_eval @ (w0 + true_delta).T
    prose_x = (torch.randn(32, 16, generator=g_w0).to(dev)) @ v0

    with torch.no_grad():
        loss_before = float(F.mse_loss(x_eval @ w0.T, y_eval).item())

    for _ in range(steps):
        idx = torch.randint(0, x_train.shape[0], (batch_size,), device=dev)
        xb = x_train[idx]
        yb = y_train[idx]
        opt.zero_grad()
        if use_autocast:
            with torch.amp.autocast("cuda", dtype=autocast_torch_dtype):
                dw = (lora_b @ lora_a) @ p0
                pred = xb @ (w0 + dw).T
                loss_task = F.mse_loss(pred, yb)
            loss_sigreg = sigreg_prenorm_epps_pulley_loss(pred.float(), num_slices=32, num_knots=9)
            loss = loss_task.float() + float(sigreg_weight) * loss_sigreg
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            dw = (lora_b @ lora_a) @ p0
            pred = xb @ (w0 + dw).T
            loss_task = F.mse_loss(pred, yb)
            loss_sigreg = sigreg_prenorm_epps_pulley_loss(pred, num_slices=32, num_knots=9)
            loss = loss_task + float(sigreg_weight) * loss_sigreg
            loss.backward()
            opt.step()

    with torch.no_grad():
        dw_final = (lora_b @ lora_a) @ p0
        pred_eval = x_eval @ (w0 + dw_final).T
        loss_after = float(F.mse_loss(pred_eval, y_eval).item())
        p0_leak = float(torch.linalg.matrix_norm(dw_final @ v0.T, ord="fro").item())
        prose_drift = float(F.mse_loss(prose_x @ (w0 + dw_final).T, prose_x @ w0.T).item())
        rankme, dead_pct = _compute_rankme_and_dead(pred_eval)

    peak_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if is_cuda else 0.0
    gain_pct = 100.0 * (loss_before - loss_after) / max(loss_before, 1e-8)

    return {
        "role": role,
        "domain": domain,
        "device": str(dev),
        "amp_dtype": effective_amp_dtype,
        "steps": steps,
        "d_model": d_model,
        "eval_samples": n_eval,
        "heldout_loss_before": round(loss_before, 6),
        "heldout_loss_after": round(loss_after, 6),
        "heldout_gain_pct": round(gain_pct, 2),
        "rankme_effective_dim": round(rankme, 3),
        "rankme_gate_passed": bool(rankme > 20.0),
        "collapsed_dims_pct": round(dead_pct, 3),
        "p0_annihilation_norm": float(f"{p0_leak:.3e}"),
        "prose_drift_mse": float(f"{prose_drift:.3e}"),
        "peak_cuda_mib": round(peak_mib, 3),
        "artifacts": {
            "v0": v0.detach().cpu(),
            "delta_w_p0": dw_final.detach().cpu(),
            "true_delta": true_delta.detach().cpu(),
        },
    }


def fuse_and_validate_two_node_bricks(
    brick_a: dict[str, Any],
    brick_b: dict[str, Any],
) -> dict[str, Any]:
    """Merge RTX 2070 + T4 P_0 bricks on CPU via Uniform T23, TSV-M, and Sparse Top-1."""
    v0 = brick_a["artifacts"]["v0"]
    dw_a = brick_a["artifacts"]["delta_w_p0"]
    dw_b = brick_b["artifacts"]["delta_w_p0"]
    tr_a = brick_a["artifacts"]["true_delta"]
    tr_b = brick_b["artifacts"]["true_delta"]

    dw_unif = 0.5 * (dw_a + dw_b)
    # TSV-M orthogonal SVD whitening blend across two bricks
    stack = 0.5 * (dw_a / dw_a.norm().clamp_min(1e-8) + dw_b / dw_b.norm().clamp_min(1e-8))
    u, _, vt = torch.linalg.svd(stack, full_matrices=False)
    scale = 0.5 * (float(dw_a.norm().item()) + float(dw_b.norm().item()))
    dw_tsvm = (u[:, :16] @ vt[:16, :]) * (scale / math.sqrt(16.0))
    # Enforce exact ker(V_0) projection after TSV-M
    p0 = torch.eye(v0.shape[1]) - (v0.T @ v0)
    dw_tsvm = dw_tsvm @ p0

    def _cos(x: torch.Tensor, y: torch.Tensor) -> float:
        return float(F.cosine_similarity(x.flatten().unsqueeze(0), y.flatten().unsqueeze(0)).item())

    leak_unif = float(torch.linalg.matrix_norm(dw_unif @ v0.T, ord="fro").item())
    leak_tsvm = float(torch.linalg.matrix_norm(dw_tsvm @ v0.T, ord="fro").item())
    cross_cos = _cos(dw_a, dw_b)
    unif_align = 0.5 * (_cos(dw_unif, tr_a) + _cos(dw_unif, tr_b))
    sparse_top1_align = 0.5 * (_cos(dw_a, tr_a) + _cos(dw_b, tr_b))

    return {
        "schema": "hivemind.jepa_x.two_node_gpu_fusion_summary/1",
        "bricks_merged": [brick_a["domain"], brick_b["domain"]],
        "cross_specialist_cosine": round(cross_cos, 4),
        "uniform_t23_p0_annihilation_norm": float(f"{leak_unif:.3e}"),
        "tsvm_whitened_p0_annihilation_norm": float(f"{leak_tsvm:.3e}"),
        "uniform_t23_target_cosine": round(unif_align, 4),
        "sparse_top1_target_cosine": round(sparse_top1_align, 4),
        "all_orthogonality_gates_passed": (leak_unif < 1e-5 and leak_tsvm < 1e-5),
    }


def seal_validation_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical SHA-256 digest to a small-case GPU/CPU validation receipt."""
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    body["receipt_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return body
