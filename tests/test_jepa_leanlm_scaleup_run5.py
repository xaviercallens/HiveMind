# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for Run 5 (`Qwen3-0.6B` + 20k+ Multi-Domain Scale-Up) utilities and algebraic P_0 invariants."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "run_jepa_leanlm_scaleup_run5_t4.py"


def _load_run5_module():
    spec = importlib.util.spec_from_file_location("run5_scaleup", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run5_scaleup"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_alpha_rename_strips_theorem_and_binder_identifiers_preserving_types() -> None:
    mod = _load_run5_module()
    sig = "theorem tadpole_flux_bound_24 (flux n_d3 : Nat) (h_sum : flux + n_d3 = 24) : flux <= 24"
    renamed = mod.alpha_rename_lean4_signature(sig, index=7)
    assert "tadpole_flux_bound_24" not in renamed
    assert "thm_anon_0007" in renamed
    assert "flux" not in renamed
    assert "n_d3" not in renamed
    assert "h_sum" not in renamed
    assert "Nat" in renamed
    assert "24" in renamed
    assert "var_0" in renamed and "var_1" in renamed and "hyp_0" in renamed


def test_projected_lora_linear_annihilates_calibration_subspace_exactly() -> None:
    mod = _load_run5_module()
    torch.manual_seed(2026)
    d_in, d_out, k, r = 64, 32, 20, 8
    base = nn.Linear(d_in, d_out, bias=False)
    wrap = mod.ProjectedLoRALinear(base, r=r, alpha=16.0)
    with torch.no_grad():
        wrap.lora_B.normal_(0.0, 0.25)

    # Orthonormal calibration basis V_0 of shape (k, d_in)
    q, _ = torch.linalg.qr(torch.randn(d_in, k, dtype=torch.float64))
    v0 = q.T.contiguous()  # (k, d_in)
    p0 = (torch.eye(d_in, dtype=torch.float64) - v0.T @ v0).to(torch.float32)
    wrap.P0 = p0
    wrap.project_nullspace_()

    # Verify associative annihilation: ||(s * B)(A @ V_0^T)||_F < 1e-5
    avt = wrap.lora_A.data @ v0.to(torch.float32).T
    prod = (wrap.scale * wrap.lora_B.data) @ avt
    assert float(torch.linalg.norm(prod).item()) < 1e-5

    # Verify zero delta on any activation lying in row(V_0)
    coeffs = torch.randn(10, k, dtype=torch.float32)
    x_in_span = coeffs @ v0.to(torch.float32)
    diff = wrap(x_in_span) - base(x_in_span)
    assert float(diff.abs().max().item()) < 1e-5


def test_build_realistic_semantic_traps_excludes_syntax_bypasses_and_self_swaps() -> None:
    mod = _load_run5_module()
    items = [
        {
            "view_a": f"theorem t_{i} (x : Nat) : x + {i} = {i} + x",
            "view_b": f"by omega -- proof_{i}",
            "domain": "lean4_proof",
            "sig_sha256": f"sha_{i:04d}",
        }
        for i in range(15)
    ]
    traps = mod.build_realistic_semantic_traps(items[:9], items[9:], count=9, seed=42)
    assert len(traps) == 9
    types = [t[3] for t in traps]
    assert types.count("type1_semantic_drift") == 3
    assert types.count("type2_vacuous_tautology") == 3
    assert types.count("type3_authentic_swapped_proof") == 3
    for sig, valid, trap, ttype in traps:
        assert "sorry" not in trap
        assert "admit" not in trap
        assert trap != valid
        if ttype == "type3_authentic_swapped_proof":
            assert "-- proof_" in trap


def test_public_clean_filter_blocks_private_commercial_tokens() -> None:
    mod = _load_run5_module()
    assert mod._is_public_clean("theorem k3_tadpole (n : Nat) : n <= 24")
    assert not mod._is_public_clean("internal veridials module")
    assert not mod._is_public_clean("optimal energy private grid")


def test_retrieval_bank_dtype_safety_and_rankme_attributes() -> None:
    mod = _load_run5_module()
    torch.manual_seed(20261130)
    n, d = 12, 32
    z_ctx = torch.randn(n, d, dtype=torch.float32)
    z_tgt = z_ctx + 0.05 * torch.randn(n, d, dtype=torch.float32)
    sigs = [f"theorem t_{i} (x : Nat) : x = x" for i in range(n)]
    docs = [f"theorem t_{i} (x : Nat) : x = x := by rfl" for i in range(n)]

    ridge_pred = mod.fit_frozen_jepa_predictor_closed_form(z_ctx, z_tgt, ridge_lambda=1e-2)
    res_ridge = mod.evaluate_retrieval_bank(sigs, docs, z_ctx, z_tgt, ridge_pred)
    assert res_ridge["pure_latent"]["recall_at_1"] >= 0.8

    hyb_pred = mod.fit_hybrid_ridge_mlp_predictor(z_ctx, z_tgt, ridge_lambda=1e-2, mlp_steps=5, mlp_lr=1e-3)
    res_hyb = mod.evaluate_retrieval_bank(sigs, docs, z_ctx, z_tgt, hyb_pred)
    assert res_hyb["pure_latent"]["recall_at_1"] >= 0.8

    iso = mod.measure_rankme_and_cosine_isotropy(z_ctx)
    assert float(iso.rankme) > 1.0
    assert 0.0 < float(iso.normalized_rankme) <= 1.0


def test_partial_progress_atomic_save_and_resume_matching(tmp_path: Path) -> None:
    mod = _load_run5_module()
    prog_path = tmp_path / "partial.json"
    base_ref = {"nll_lean_abs_full": 3.56364, "nll_disjoint_wikitext_test": 3.68861}
    fac = {
        "NTP": [{"arm_name": "NTP", "seed": 20261129, "rankme": 59.0}],
        "NTP+P0": [],
    }
    flag = {"Flagship_NTP_Unproj_600s": {"arm_name": "Flagship_NTP_Unproj_600s", "steps": 600}}
    mod.save_partial_progress_atomic(
        prog_path,
        base_summary=base_ref,
        factorial_runs=fac,
        flagship_runs=flag,
        last_completed="factorial:NTP:seed=20261129",
    )

    loaded_fac, loaded_flag, reused = mod.load_matching_partial_progress(
        prog_path,
        base_summary=base_ref,
        valid_arm_names=["NTP", "NTP+P0"],
        valid_seeds=[20261129, 20261130],
    )
    assert reused == 2
    assert len(loaded_fac["NTP"]) == 1
    assert loaded_fac["NTP"][0]["seed"] == 20261129
    assert "Flagship_NTP_Unproj_600s" in loaded_flag

    # Mismatched Base reference must reject stale progress cleanly
    mismatched_fac, mismatched_flag, reused_bad = mod.load_matching_partial_progress(
        prog_path,
        base_summary={"nll_lean_abs_full": 9.99, "nll_disjoint_wikitext_test": 3.68861},
        valid_arm_names=["NTP", "NTP+P0"],
        valid_seeds=[20261129, 20261130],
    )
    assert reused_bad == 0
    assert mismatched_fac["NTP"] == []
    assert mismatched_flag == {}
