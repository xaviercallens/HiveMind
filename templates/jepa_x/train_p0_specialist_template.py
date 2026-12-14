#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Reusable Standalone Template: Train a ker(V_0) P_0 Specialist Brick with Pre-Norm SIGReg.

Demonstrates every mandatory HiveMind JEPA-X invariant in ~160 lines of clean PyTorch:
  1. Frozen orthonormal calibration basis V_0 & orthogonal projector P_0 = I - V_0^T V_0.
  2. Strict Turing/Ada precision handling (FP16 on SM 7.5, BF16 on SM >= 8.0, FP32 on CPU)
     with FP32 master adapter weights.
  3. Pre-normalization O(D) SIGReg (Epps-Pulley) preventing dimensional collapse (RankMe > 20).
  4. Validation-only checkpoint selection; held-out test set scored ONCE at the end.
  5. Hard promotion gates (`||B A P_0 V_0^T||_F < 1e-5`, prose drift ~0, `RankMe > 20`)
     and canonical SHA-256 receipt output ready for SocrateAI GCS Datalake archival.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hivemind.jepa.reachy_mini_jepa import sigreg_prenorm_epps_pulley_loss  # noqa: E402
from hivemind.jepa.small_case_gpu_validator import select_turing_safe_amp_dtype  # noqa: E402


def compute_rankme(z: torch.Tensor) -> tuple[float, float]:
    """Compute effective spectral rank (RankMe) and % collapsed dimensions."""
    zc = z - z.mean(dim=0, keepdim=True)
    _, s, _ = torch.linalg.svd(zc, full_matrices=False)
    s2 = s * s
    p = s2 / s2.sum().clamp_min(1e-12)
    rankme = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())
    dead_pct = 100.0 * float((z.std(dim=0, unbiased=False) < 1e-2).float().mean().item())
    return rankme, dead_pct


def train_p0_specialist_template(
    *,
    domain: str = "custom_domain",
    device: str = "cpu",
    d_model: int = 128,
    rank: int = 8,
    steps: int = 48,
    sigreg_weight: float = 0.08,
    seed: int = 42,
) -> dict[str, Any]:
    """Train one validation-selected ker(V_0) specialist brick and return a SHA-256 sealed receipt."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"

    if is_cuda:
        maj, min_cc = torch.cuda.get_device_capability(dev)
        amp_dtype = select_turing_safe_amp_dtype(maj, min_cc)["autocast_dtype"]
    else:
        amp_dtype = "float32"

    use_autocast = is_cuda and amp_dtype in ("float16", "bfloat16")
    ac_dtype = torch.float16 if amp_dtype == "float16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(is_cuda and amp_dtype == "float16"))

    # 1. Calibrate frozen protected subspace V_0 (prose / base capabilities) and projector P_0
    g_v0 = torch.Generator().manual_seed(101)
    q_v, _ = torch.linalg.qr(torch.randn(16, d_model, generator=g_v0).T, mode="reduced")
    v0 = q_v.T.contiguous().to(dev)
    p0 = torch.eye(d_model, device=dev) - (v0.T @ v0)

    g_w0 = torch.Generator().manual_seed(202)
    w0 = (torch.randn(d_model, d_model, generator=g_w0) / math.sqrt(d_model)).to(dev)

    # 2. Disjoint train / validation / test splits strictly inside ker(V_0) + prose probe in span(V_0)
    g_dom = torch.Generator().manual_seed(seed + 999)
    scale = 0.35 / math.sqrt(float(max(rank, 1)))
    true_delta = ((torch.randn(d_model, rank, generator=g_dom) * scale) @ (torch.randn(rank, d_model, generator=g_dom) * scale)).to(dev) @ p0

    def _sample(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = (torch.from_numpy(rng.normal(0.0, 1.0, size=(n, d_model)).astype(np.float32)) @ p0.cpu()).to(dev)
        return x, x @ (w0 + true_delta).T

    x_train, y_train = _sample(128)
    x_val, y_val = _sample(96)
    x_test, y_test = _sample(128)
    prose_x = (torch.randn(32, 16, generator=g_w0).to(dev)) @ v0

    # 3. Trainable FP32 master LoRA adapter projected into ker(V_0)
    lora_a = nn.Parameter((torch.randn(rank, d_model, generator=g_dom) * 0.02).to(dev))
    lora_b = nn.Parameter(torch.zeros(d_model, rank, device=dev))
    opt = torch.optim.AdamW([lora_a, lora_b], lr=3.5e-2, weight_decay=1e-4)

    with torch.no_grad():
        test_loss_before = float(F.mse_loss(x_test @ w0.T, y_test).item())
        best_val_loss = float(F.mse_loss(x_val @ w0.T, y_val).item())
        best_step = 0
        best_a = lora_a.detach().cpu().clone()
        best_b = lora_b.detach().cpu().clone()

    for step in range(1, steps + 1):
        idx = torch.randint(0, x_train.shape[0], (24,), device=dev)
        xb, yb = x_train[idx], y_train[idx]
        opt.zero_grad()
        if use_autocast:
            with torch.amp.autocast("cuda", dtype=ac_dtype):
                dw = (lora_b @ lora_a) @ p0
                pred = xb @ (w0 + dw).T
                loss_task = F.mse_loss(pred, yb)
            loss = loss_task.float() + sigreg_weight * sigreg_prenorm_epps_pulley_loss(pred.float(), num_slices=32, num_knots=9)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            dw = (lora_b @ lora_a) @ p0
            pred = xb @ (w0 + dw).T
            loss = F.mse_loss(pred, yb) + sigreg_weight * sigreg_prenorm_epps_pulley_loss(pred, num_slices=32, num_knots=9)
            loss.backward()
            opt.step()

        # Select checkpoint strictly on validation split
        with torch.no_grad():
            val_loss = float(F.mse_loss(x_val @ (w0 + (lora_b @ lora_a) @ p0).T, y_val).item())
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step = step
                best_a = lora_a.detach().cpu().clone()
                best_b = lora_b.detach().cpu().clone()

    # 4. Restore validation-selected adapter and evaluate held-out test set ONCE
    with torch.no_grad():
        dw_best = (best_b.to(dev) @ best_a.to(dev)) @ p0
        pred_test = x_test @ (w0 + dw_best).T
        test_loss_after = float(F.mse_loss(pred_test, y_test).item())
        p0_leak = float(torch.linalg.matrix_norm(dw_best @ v0.T, ord="fro").item())
        prose_drift = float(F.mse_loss(prose_x @ (w0 + dw_best).T, prose_x @ w0.T).item())
        rankme, dead_pct = compute_rankme(pred_test)

    gain_pct = 100.0 * (test_loss_before - test_loss_after) / max(test_loss_before, 1e-8)
    gates_passed = bool(p0_leak < 1e-5 and prose_drift < 1e-8 and rankme > 20.0 and dead_pct == 0.0 and gain_pct > 10.0)

    body: dict[str, Any] = {
        "schema": "hivemind.jepa_x.template_p0_training_receipt/1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "domain": domain,
        "device": str(dev),
        "amp_dtype": amp_dtype,
        "selection_protocol": "validation_only_single_final_test",
        "selected_step": best_step,
        "best_validation_loss": round(best_val_loss, 6),
        "test_loss_before": round(test_loss_before, 6),
        "test_loss_after": round(test_loss_after, 6),
        "test_gain_pct": round(gain_pct, 2),
        "rankme_effective_dim": round(rankme, 3),
        "collapsed_dims_pct": round(dead_pct, 3),
        "p0_annihilation_norm": float(f"{p0_leak:.3e}"),
        "prose_drift_mse": float(f"{prose_drift:.3e}"),
        "all_promotion_gates_passed": gates_passed,
    }
    body["receipt_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    return body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", default="custom_domain")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-receipt", type=Path, default=None)
    args = parser.parse_args(argv)

    rec = train_p0_specialist_template(
        domain=args.domain,
        device=args.device,
        steps=args.steps,
        seed=args.seed,
    )
    if args.out_receipt is not None:
        args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.out_receipt.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2))
    return 0 if rec["all_promotion_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
