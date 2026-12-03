# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Deterministic CPU unit tests for JEPA-LeanLM Daytime T4 Production Goal, Closed-Loop Evaluator & Workflow."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mod(rel_path: str, name: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_prod_goal_spec_and_9gate_scorer() -> None:
    goal_spec = json.loads((REPO_ROOT / "artifacts/experiments/JEPA_LEANLM_PROD_GOAL.json").read_text(encoding="utf-8"))
    assert len(goal_spec["gates"]) == 9
    assert goal_spec["hardware_invariants"]["min_free_vram_mib"] == 4300

    loop_mod = _load_mod("scripts/jepa_leanlm_daytime_prod_loop.py", "daytime_prod_loop_mod")

    # Synthetic passing receipts across all GPU & live serving gates
    run8_ok = {
        "stages": {
            "8c": {
                "arms": {
                    "Run8C_Unified": {
                        "final": {
                            "mean_lean4_gain_full": 0.62,
                            "mean_6domain_gain_full": 0.38,
                            "rankme": 112.4,
                            "max_p0_annihilation_norm": 4.2e-7,
                            "prose_drift": {
                                "prose_wiki_test": {"mean": -0.002},
                                "prose_lambada": {"mean": -0.008},
                            },
                            "cybernative_cve_token_dpo_200": {"dpo_pref_acc": 0.98, "dpo_reward_auroc": 0.972},
                            "retrieval_verbatim_256": {"pure_latent": {"recall_at_5": 0.72}},
                            "retrieval_alpha_renamed_256": {"pure_latent": {"recall_at_5": 0.48}},
                            "lean4_semantic_traps_40": {"test_auroc": 0.91},
                        }
                    }
                }
            }
        }
    }
    core32_ok = {
        "conditions": {
            "Base_15B": {"summary": {"pass_at_n_oracle": 0.50, "unranked_sample_pass_at_1": 0.30, "jepa_reranked_top1_pass": 0.35}},
            "Run8C_Unified_7B_NF4": {"summary": {"pass_at_n_oracle": 0.75, "unranked_sample_pass_at_1": 0.50, "jepa_reranked_top1_pass": 0.62}},
        }
    }
    m2f_rl_ok = {
        "scales": {
            "7b": {
                "evaluations": {
                    "Base_7b": {"minif2f_test": {"summary": {"pass_at_n_oracle": 0.20}}},
                    "P0_Kernel_GRPO_7b": {
                        "minif2f_test": {"summary": {"pass_at_n_oracle": 0.28}},
                        "proofnet": {"summary": {"pass_at_n_oracle": 0.12}},
                        "max_p0_annihilation_norm": 6.1e-7,
                    },
                }
            }
        }
    }
    status = loop_mod.score_production_gates(
        goal_spec=goal_spec,
        run7=None,
        run8=run8_ok,
        core32=core32_ok,
        m2f_rl=m2f_rl_ok,
        live_health={"endpoint_8094_ok": True, "embedder_8096_ok": True, "embedder_vram_mib": 0},
        v3_canary_info={"gguf_verified": True},
    )
    assert status["gpu_gates_passed"] == 6
    assert status["verdicts"]["G7_PROD_GGUF_CANARY_SERVE"]["passed"] is True

    # Non-regression guard: excessive prose drift MUST fail G1
    run8_bad = json.loads(json.dumps(run8_ok))
    run8_bad["stages"]["8c"]["arms"]["Run8C_Unified"]["final"]["prose_drift"]["prose_wiki_test"]["mean"] = 0.025
    status_bad = loop_mod.score_production_gates(
        goal_spec=goal_spec, run7=None, run8=run8_bad, core32=core32_ok, m2f_rl=m2f_rl_ok
    )
    assert status_bad["verdicts"]["G1_ZERO_FORGET"]["passed"] is False


def test_pillar7_federated_swarm_p0_linear_fusion_preserves_kernel_membership() -> None:
    import torch

    fus_mod = _load_mod("scripts/verify_federated_p0_swarm_fusion.py", "pillar7_swarm_fusion_mod")
    torch.manual_seed(123)
    d_in, d_out, k_prot, rank = 32, 24, 8, 4
    # Orthonormal calibration basis V_0 of shape (k_prot, d_in)
    q, _ = torch.linalg.qr(torch.randn(d_in, k_prot, dtype=torch.float64))
    v0 = q.T  # (k_prot, d_in), v0 @ v0.T == I_k
    p0 = torch.eye(d_in, dtype=torch.float64) - v0.T @ v0

    # Create 3 independent community specialists strictly projected onto ker(V_0)
    specialists = []
    for idx, w in enumerate((0.5, 0.3, 0.7)):
        a = (torch.randn(rank, d_in, dtype=torch.float64) @ p0).to(torch.float32)
        b = torch.randn(d_out, rank, dtype=torch.float32)
        specialists.append((f"spec_{idx}", {"lora_rank": rank, "lora_alpha": 2 * rank, "lora_state_dict": {"layers.0.o_proj": {"lora_A": a, "lora_B": b}}}, w))

    fused_sd, stats = fus_mod.fuse_p0_specialist_lora_checkpoints(specialists, target_rank=8, target_alpha=16.0)
    assert stats["num_modules"] == 1
    annih = fus_mod.measure_fusion_annihilation_against_basis(
        fused_sd, {"layers.0.o_proj": v0.to(torch.float32)}, lora_rank=8, lora_alpha=16.0
    )
    # Empirical confirmation of Lean 4 Theorem T23: fused swarm stays strictly inside ker(V_0)!
    assert annih < 1e-5, f"Expected < 1e-5 annihilation norm, got {annih}"


def test_pillar3_jepa_bfs_node_ordering_by_energy() -> None:
    import heapq

    bfs_mod = _load_mod("scripts/jepa_lean4_interactive_tree_search.py", "pillar3_bfs_mod")
    n_dead = bfs_mod.ProofSearchNode(energy=0.85, depth=1, tactics=("trivial",), goal_state="⊢ False")
    n_valid = bfs_mod.ProofSearchNode(energy=0.12, depth=1, tactics=("omega",), goal_state="⊢ n + 0 = n")
    pq = [n_dead, n_valid]
    heapq.heapify(pq)
    # Theorem T24: lowest JEPA energy expands strictly first!
    assert heapq.heappop(pq).tactics == ("omega",)
