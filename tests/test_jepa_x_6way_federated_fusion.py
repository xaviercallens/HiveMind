#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for Phase 6 6-Way Federated HiveMind Swarm Linear Fusion in ker(V_0) (Theorem T23)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from verify_federated_p0_swarm_fusion import (  # noqa: E402
    fuse_p0_specialist_lora_checkpoints,
    measure_fusion_annihilation_against_basis,
)
from verify_jepa_x_6way_federated_fusion import compute_pairwise_interference_and_svd_curve  # noqa: E402


def test_6way_federated_linear_fusion_preserves_ker_v0_and_orthogonality() -> None:
    torch.manual_seed(2026)
    d_in, d_out, k_prot, rank = 64, 48, 24, 4
    # Orthonormal protected basis V_0 of shape (k_prot, d_in)
    q, _ = torch.linalg.qr(torch.randn(d_in, k_prot, dtype=torch.float64))
    v0 = q.T.contiguous()  # (k_prot, d_in)
    p0 = torch.eye(d_in, dtype=torch.float64) - v0.T @ v0

    # Create 6 independent P_0-projected LoRA specialists strictly in ker(V_0)
    specialists = []
    for i in range(6):
        la = torch.randn(rank, d_in, dtype=torch.float64) @ p0
        lb = torch.randn(d_out, rank, dtype=torch.float64)
        ck = {
            "lora_rank": rank,
            "lora_alpha": float(rank * 2),
            "lora_state_dict": {
                "layers.27.o_proj": {"lora_A": la.to(torch.float32), "lora_B": lb.to(torch.float32)},
                "layers.27.gate_proj": {"lora_A": la.to(torch.float32), "lora_B": lb.to(torch.float32)},
            },
        }
        specialists.append((f"spec_{i}", ck, 1.0 / 6.0))

    geom = compute_pairwise_interference_and_svd_curve(specialists, ranks=(4, 8, 16, 24))
    assert geom["num_common_modules"] == 2
    assert len(geom["specialist_names"]) == 6
    assert geom["svd_energy_retention_by_rank"]["24"] >= 0.999999
    assert geom["mean_abs_offdiag_cosine"] < 0.35

    # Verify exact algebraic identity of low-rank Frobenius cosine vs dense float64 matrix inner product
    d0 = 2.0 * (specialists[0][1]["lora_state_dict"]["layers.27.o_proj"]["lora_B"].double() @ specialists[0][1]["lora_state_dict"]["layers.27.o_proj"]["lora_A"].double())
    d1 = 2.0 * (specialists[1][1]["lora_state_dict"]["layers.27.o_proj"]["lora_B"].double() @ specialists[1][1]["lora_state_dict"]["layers.27.o_proj"]["lora_A"].double())
    dense_cos = float((d0 * d1).sum() / (torch.linalg.norm(d0) * torch.linalg.norm(d1)))
    assert abs(geom["pairwise_cosine_matrix"]["spec_0"]["spec_1"] - dense_cos) < 1e-4

    fused_sd, _ = fuse_p0_specialist_lora_checkpoints(specialists, target_rank=16, target_alpha=32.0)
    max_norm = measure_fusion_annihilation_against_basis(
        fused_sd,
        {"layers.27.o_proj": v0, "layers.27.gate_proj": v0},
        lora_rank=16,
        lora_alpha=32.0,
    )
    assert max_norm < 1e-5, f"Theorem T23 violation: ||DeltaW_swarm V_0^T|| = {max_norm}"
