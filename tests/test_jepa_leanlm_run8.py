# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Deterministic CPU unit tests for JEPA-LeanLM Run 8 (Queue-InfoNCE, Tactic-Trajectory JEPA, and Kernel Pass@K Reranking)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import random
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mod(rel_path: str, name: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_latent_memory_queue_fifo_and_symmetric_infonce_gradients() -> None:
    r8 = _load_mod("scripts/run_jepa_leanlm_run8_overnight_limits_t4.py", "run8_mod")
    torch.manual_seed(7)
    q = r8.LatentMemoryQueue(capacity=8, dim=16, device=torch.device("cpu"))

    # Fill past capacity to test wraparound FIFO
    for _ in range(5):
        q.enqueue(torch.randn(3, 16), torch.randn(3, 16))
    assert q.size == 8

    # Even with micro_bs = 1 (single positive pair!), Queue-InfoNCE produces valid finite gradients against 8 negatives!
    za = torch.randn(1, 16, requires_grad=True)
    zb = torch.randn(1, 16, requires_grad=True)
    loss = q.symmetric_queue_infonce(za, zb, temperature=0.1)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()
    assert za.grad is not None and zb.grad is not None
    assert float(za.grad.abs().sum().item()) > 0.0


def test_tactic_trajectory_splitter_and_reranking_metrics() -> None:
    r8 = _load_mod("scripts/run_jepa_leanlm_run8_overnight_limits_t4.py", "run8_mod_sp")
    rng = random.Random(42)
    sp = r8.split_lean4_tactic_trajectory(
        "theorem foo (a b : Nat) : a + b = b + a",
        ":= by\n  intro h\n  rw [Nat.add_comm]\n  omega",
        rng,
    )
    assert sp is not None
    state_ctx, next_tactics = sp
    assert "theorem foo" in state_ctx
    assert len(next_tactics.strip()) >= 3

    kb = _load_mod("scripts/benchmark_lean4_kernel_passk_jepa_rerank.py", "run8_kb_mod")
    assert len(kb.BENCHMARK_THEOREMS_32) == 32
    assert kb.clean_generated_tactic_body("omega\n```") == ":= by\n  omega"

    metrics = kb.compute_reranking_metrics(
        [
            {
                "greedy_passed": False,
                "unranked_pass_rate": 0.25,
                "jepa_top1_passed": True,
                "jepa_top2_passed": True,
                "any_passed": True,
                "jepa_first_pass_rank": 1,
                "expected_random_calls": 3.0,
            },
            {
                "greedy_passed": True,
                "unranked_pass_rate": 0.5,
                "jepa_top1_passed": True,
                "jepa_top2_passed": True,
                "any_passed": True,
                "jepa_first_pass_rank": 1,
                "expected_random_calls": 1.8,
            },
        ]
    )
    assert metrics["jepa_reranked_top1_pass"] == 1.0
    assert metrics["unranked_sample_pass_at_1"] == 0.375
    assert metrics["kernel_call_reduction_factor"] == 2.4


def test_minif2f_proofnet_grpo_advantages_and_cleaners() -> None:
    mrl = _load_mod("scripts/run_jepa_leanlm_minif2f_proofnet_kernel_rl_p0_t4.py", "run8_mrl_mod")
    # Uniform all-fail and all-pass groups have identically 0 GRPO advantage (Lean 4 Theorem T22)
    assert mrl.compute_grpo_group_advantages([0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0, 0.0]
    assert mrl.compute_grpo_group_advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0]
    # Mixed group gives strictly positive advantage for verified proofs and negative for rejected proofs
    adv = mrl.compute_grpo_group_advantages([1.0, 0.0, 0.0, 0.0])
    assert adv[0] > 1.0 and all(a < 0.0 for a in adv[1:])
    assert abs(sum(adv)) < 1e-6

    sig = mrl.strip_sorry_to_header("theorem foo (n : ℕ) : n + 0 = n := by sorry")
    assert sig == "theorem foo (n : ℕ) : n + 0 = n"
    assert mrl.extract_theorem_ident(sig, "fallback") == "foo"
    assert mrl.clean_mathlib_tactic_body("ring\nend\n```") == ":= by\n  ring"


def test_gradcache_live_batch_contrastive_and_vicreg_anti_collapse() -> None:
    r8 = _load_mod("scripts/run_jepa_leanlm_run8_overnight_limits_t4.py", "run8_mod_gc")
    torch.manual_seed(11)
    zs = torch.randn(16, 32, requires_grad=True)
    zp = (zs.detach() + 0.1 * torch.randn(16, 32)).requires_grad_(True)
    za = (zs.detach() + 0.1 * torch.randn(16, 32)).requires_grad_(True)
    zt = torch.randn(16, 32, requires_grad=True)
    loss, stats = r8.compute_live_batch_contrastive_loss(zs, zp, za, zt)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()
    assert zs.grad is not None and zp.grad is not None and za.grad is not None and zt.grad is not None
    # VICReg must strictly penalize collapsed constant representations vs isotropic Gaussian
    v_iso = r8.compute_vicreg_var_cov_loss(torch.randn(16, 32))
    v_col = r8.compute_vicreg_var_cov_loss(torch.ones(16, 32))
    assert float(v_col.item()) > float(v_iso.item())
