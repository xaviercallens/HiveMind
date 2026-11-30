# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit & integration tests for JEPA-LeanLM v2 Scientific Paper Optimizer (Run 2 Lean 4 & Run 3 Multi-Dataset)."""

from __future__ import annotations

from pathlib import Path
import torch

from hivemind.jepa.jepa_leanlm_server import IndexedLean4Theorem, _extract_identifiers
from hivemind.jepa.jepa_leanlm_v2_optimizer import (
    JepaLeanLMV2RunConfig,
    compute_epistemic_trap_margin_loss,
    compute_vicreg_rankme_loss,
    extract_lean4_tactic_skeleton,
    extract_python_spec_impl_pairs_from_repo,
    fit_hybrid_ridge_mlp_predictor,
    run_jepa_leanlm_v2_improvement_experiment,
    synthesize_epistemic_trap_proof,
)


def test_extract_lean4_tactic_skeleton_and_epistemic_trap_synthesis() -> None:
    proof = ":= by\n  intro x y\n  have h1 : x = y := by rfl\n  rw [h1]\n  simp\n  omega"
    skel = extract_lean4_tactic_skeleton(proof)
    assert skel.startswith("by ")
    assert "intro" in skel and "have" in skel and "rw" in skel and "omega" in skel

    t0, ax0 = synthesize_epistemic_trap_proof("theorem t : True", proof, step_idx=0)
    t1, ax1 = synthesize_epistemic_trap_proof("theorem t : True", proof, step_idx=1)
    t2, ax2 = synthesize_epistemic_trap_proof("theorem t : True", proof, step_idx=2)
    assert ax0 == "axis1_kernel_bypass" and "sorry" in t0
    assert ax1 == "axis2_semantic_drift" and "REJECT_SEMANTIC_DRIFT" in t1
    assert ax2 == "axis3_physical_vacuity" and "REJECT_PHYSICAL_VACUITY" in t2


def test_vicreg_rankme_and_epistemic_trap_margin_losses() -> None:
    torch.manual_seed(42)
    z_a = torch.randn(8, 32, requires_grad=True)
    z_b = z_a + 0.05 * torch.randn(8, 32)
    z_trap = -z_a + 0.1 * torch.randn(8, 32)

    vic_loss, vic_diag = compute_vicreg_rankme_loss(z_a, z_b)
    assert vic_loss.ndim == 0 and float(vic_loss.item()) >= 0.0
    assert "var_loss" in vic_diag and "cov_loss" in vic_diag

    trap_loss, trap_diag = compute_epistemic_trap_margin_loss(z_a, z_b, z_trap, margin=0.35)
    assert trap_loss.ndim == 0
    assert trap_diag["mean_energy_trap"] > trap_diag["mean_energy_valid"]
    assert trap_diag["trap_separation_rate"] == 1.0


def test_hybrid_ridge_mlp_predictor_and_python_repo_extractor(tmp_path: Path) -> None:
    torch.manual_seed(7)
    z_ctx = torch.randn(16, 24, dtype=torch.float64)
    w_true = torch.randn(24, 24, dtype=torch.float64)
    z_tgt = torch.nn.functional.normalize(z_ctx @ w_true.T, p=2.0, dim=-1)

    pred = fit_hybrid_ridge_mlp_predictor(z_ctx, z_tgt, mlp_steps=10, seed=7)
    out = pred(z_ctx)
    assert out.shape == (16, 24)
    cos = (out * z_tgt).sum(dim=-1).mean().item()
    assert cos > 0.85

    py_dir = tmp_path / "sample_py"
    py_dir.mkdir(parents=True)
    (py_dir / "physics_solver.py").write_text(
        '''def compute_tadpole_flux_margin(flux: int, branes: int) -> int:
    """Compute the K3 x T2 tadpole flux margin relative to 24."""
    total = int(flux) + int(branes)
    margin = 24 - total
    return max(0, margin)
''',
        encoding="utf-8",
    )
    extracted = extract_python_spec_impl_pairs_from_repo(py_dir, source_tag="py_test", max_pairs=10)
    assert len(extracted) == 1
    assert "python_def compute_tadpole_flux_margin" in extracted[0].theorem_signature
    assert "margin = 24 - total" in extracted[0].proof_term


def test_run_jepa_leanlm_v2_improvement_experiment_synthetic(tmp_path: Path) -> None:
    synthetic_items = [
        IndexedLean4Theorem(
            item_id=f"syn_thm_{i:03d}",
            source="hivemind_spec_lean4" if i % 2 == 0 else "user_string_vacua_dualscale",
            file_path=f"Synthetic_{i:02d}.lean",
            theorem_signature=f"theorem syn_bound_{i:02d} (n : Nat) (h : n = {i}) : n + 0 = {i}",
            proof_term=f":= by\n  rw [Nat.add_zero]\n  exact h",
            identifiers=_extract_identifiers(f"syn_bound_{i:02d} Nat add_zero"),
        )
        for i in range(20)
    ]
    cfg = JepaLeanLMV2RunConfig(
        steps=6,
        batch_size=4,
        d_model=64,
        n_heads=4,
        n_layers=2,
        lora_rank=8,
        prefer_cuda=False,
        output_dir=tmp_path / "out_v2",
    )
    receipt = run_jepa_leanlm_v2_improvement_experiment(
        cfg,
        indexed_theorems=synthetic_items,
        receipt_path=tmp_path / "v2_receipt.json",
    )
    assert receipt["schema"] == "hivemind.jepa.jepa_leanlm_v2_run2/1"
    assert (tmp_path / "v2_receipt.json").is_file()
    assert (tmp_path / "out_v2" / "lean4_jepa_v2_lecun_t4.pt").is_file()
    assert receipt["nullspace_rescue"]["annihilation_norm"] < 1e-6
    assert "Run1_J_pairs_baseline" in receipt["arms"]
    assert "Run2_J_v2_lecun_improved" in receipt["arms"]
