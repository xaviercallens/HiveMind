# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Deterministic CPU unit tests for JEPA-LeanLM Run 7 (Thin-V0 null-space LoRA & completion-only CVE DPO)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_run7_module() -> Any:
    path = REPO_ROOT / "scripts" / "run_jepa_leanlm_run7_t4.py"
    spec = importlib.util.spec_from_file_location("run7_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_thin_projected_lora_matches_dense_p0_and_annihilates_v0() -> None:
    run7 = _load_run7_module()
    torch.manual_seed(123)
    d_in, d_out, k, r = 32, 24, 10, 4
    base = nn.Linear(d_in, d_out, bias=False)
    wrap = run7.ThinProjectedLoRALinear(base, r=r, alpha=8.0)

    # Orthonormal basis V0 (k x d_in)
    q, _ = torch.linalg.qr(torch.randn(d_in, k))
    v0 = q.T.contiguous()  # (k, d_in)
    p0_dense = torch.eye(d_in) - v0.T @ v0

    wrap.set_v0(v0)
    with torch.no_grad():
        wrap.lora_B.copy_(torch.randn_like(wrap.lora_B))
    wrap.active = True

    # Thin projection equals dense A @ P_0 to machine precision
    a_raw = torch.randn(r, d_in)
    with torch.no_grad():
        wrap.lora_A.copy_(a_raw)
    a_eff = wrap.effective_lora_a()
    assert torch.allclose(a_eff, a_raw @ p0_dense, atol=1e-5)

    # Exact annihilation on span(V0): delta(x) == 0 for any x in row-span(V0)
    x_cal = torch.randn(6, k) @ v0
    out_with = wrap(x_cal)
    out_base = base(x_cal)
    assert torch.allclose(out_with, out_base, atol=1e-5)

    # Non-zero delta in the orthogonal complement
    x_orth = torch.randn(6, d_in) @ p0_dense
    assert float(torch.linalg.norm(wrap(x_orth) - base(x_orth)).item()) > 1e-3

    # Backward gradient through active ThinProjectedLoRALinear preserves exact null-space invariance
    loss = wrap(x_orth).pow(2).mean()
    loss.backward()
    assert wrap.lora_A.grad is not None and wrap.lora_B.grad is not None
    grad_proj_leak = float(torch.linalg.norm(wrap.lora_A.grad @ v0.T).item())
    assert grad_proj_leak < 1e-5


def test_completion_only_dpo_loss_prefers_higher_chosen_margin() -> None:
    run7 = _load_run7_module()
    ref_c = torch.tensor([-10.0, -8.0])
    ref_r = torch.tensor([-10.0, -8.0])

    # Policy assigns higher prob to chosen vs rejected -> positive margin, lower DPO loss
    good_c = torch.tensor([-8.0, -6.0], requires_grad=True)
    good_r = torch.tensor([-12.0, -10.0], requires_grad=True)
    loss_good, m_good = run7.compute_dpo_loss_from_logprobs(
        good_c, good_r, ref_c, ref_r, pol_chosen_mean=torch.tensor([-0.4, -0.3]), beta=0.1, sft_anchor=0.15
    )

    bad_c = torch.tensor([-12.0, -10.0], requires_grad=True)
    bad_r = torch.tensor([-8.0, -6.0], requires_grad=True)
    loss_bad, m_bad = run7.compute_dpo_loss_from_logprobs(
        bad_c, bad_r, ref_c, ref_r, pol_chosen_mean=torch.tensor([-0.6, -0.5]), beta=0.1, sft_anchor=0.15
    )

    assert float(m_good.mean().item()) > 0.0
    assert float(m_bad.mean().item()) < 0.0
    assert float(loss_good.item()) < float(loss_bad.item())
    loss_good.backward()
    assert good_c.grad is not None and good_r.grad is not None
    # Increasing chosen log-prob decreases loss (negative grad); increasing rejected increases loss (positive grad)
    assert bool((good_c.grad < 0).all())
    assert bool((good_r.grad > 0).all())
