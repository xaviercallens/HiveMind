#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Reproducible CPU benchmark and sealed receipt generator for the E8 & Frustration Bridge.

Executes and seals every Tier B benchmark linking the arithmetic frustration bridge to
HiveMind certified E8 compression and JEPA-X world-model pruning / E8 rollout caching:
  1. Exact Ramanujan tau, 24-Niemeier Euler & Mobius-Dirichlet defect kill-test,
     interval-certified Leech sigma* (IEEE-754 + mpmath.iv cross-check), and high-precision
     auto-dual scale symmetry / indicative curvature kappa(L).
  2. Certified interval lattice compression (Z, A2, E8) + adaptive selector on dense isotropic
     vs sparse tensors + tampered-codeword negative controls.
  3. JEPA-X Stage-0 exact-law pre-filter (harmonic, CHALLENGE-X3 crash Clausius-Duhem, Reachy Mini
     CBF) + exact rational pruning (20,000 branches + eps/10 negative control) + real trained
     PyTorch MLP surrogate with compact-box IBP/Lipschitz error certification.
  4. JEPA-X E8 Voronoi-cell trajectory grouping (contractive/neutral/expanding + linear negative
     control) and 64D (8x8 exact E8 blocks) Reachy-Mini-dimension latent rollout cache.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from hivemind.compress.certified_lattice_bridge import (
    build_frustration_bridge_ledger,
    certify_lattice_quantization_error,
    certify_quantized_codewords,
    select_optimal_lattice_for_tensor,
)
from hivemind.compress.lattice_quantizer import DECODERS
from hivemind.jepa.certified_e8_jepa_pruning import (
    CertifiedJepaBranchPruner,
    E8TrajectoryCellCache,
    ExactPhysicalLawPreFilter,
    audit_e8_trajectory_grouping,
    certify_surrogate_error_on_compact_box,
    compute_mlp_lipschitz_upper_bound,
    margin_enforced_jepa_energy_loss,
    run_harmonic_rational_pruning_benchmark,
)
from hivemind.jepa.crash_elastoplastic_oracle import integrate_elastoplastic_crash_chain
from hivemind.jepa.reachy_mini_jepa import LATENT_DIM, MAX_NECK_YAW_DIFF_RAD

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECEIPT_PATH = (
    REPO_ROOT / "artifacts" / "experiments" / "E_E8_BRIDGE_HIVEMIND_JEPAX_RECEIPT_2026-12-15.json"
)


def _train_certified_harmonic_mlp(seed: int = 42) -> dict[str, Any]:
    """Train a compact PyTorch MLP surrogate on H(q, p) = (q^2 + p^2) / 2 and certify eps_cert."""
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    model = nn.Sequential(
        nn.Linear(2, 24),
        nn.Tanh(),
        nn.Linear(24, 24),
        nn.Tanh(),
        nn.Linear(24, 1),
    )

    x_train = torch.from_numpy(np_rng.uniform(-1.2, 1.2, size=(1600, 2)).astype(np.float32))
    h_train = 0.5 * (x_train[:, 0] ** 2 + x_train[:, 1] ** 2)
    target_e0 = 0.50
    valid_tol = 0.03
    valid_mask = torch.abs(h_train - target_e0) <= valid_tol

    opt = torch.optim.Adam(model.parameters(), lr=1.5e-2)
    initial_loss = 0.0
    final_loss = 0.0
    for epoch in range(320):
        opt.zero_grad()
        pred = model(x_train).squeeze(-1)
        loss = margin_enforced_jepa_energy_loss(
            pred,
            h_train,
            target_e0=target_e0,
            valid_mask=valid_mask,
            target_epsilon=0.08,
            valid_tol=valid_tol,
            margin_weight=0.08,
        )
        if epoch == 0:
            initial_loss = float(loss.item())
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
    model.eval()

    # Exact Lipschitz upper bound of H(q, p) = 0.5 * (q^2 + p^2) on [-1.2, 1.2]^2:
    # ||grad H(q, p)||_2 = ||(q, p)||_2 <= sqrt(1.2^2 + 1.2^2) = 1.2 * sqrt(2).
    exact_lip_ub = math.sqrt(1.2 * 1.2 + 1.2 * 1.2)
    cert = certify_surrogate_error_on_compact_box(
        model,
        lambda pts: 0.5 * (pts[:, 0] ** 2 + pts[:, 1] ** 2),
        box_lo=(-1.2, -1.2),
        box_hi=(1.2, 1.2),
        exact_lipschitz_upper=exact_lip_ub,
        grid_points_per_dim=95,
    )

    # Evaluate certified pruning on 2,000 fresh held-out points
    x_eval = np_rng.uniform(-1.2, 1.2, size=(2000, 2))
    h_eval = 0.5 * (x_eval[:, 0] ** 2 + x_eval[:, 1] ** 2)
    with torch.no_grad():
        pred_eval = model(torch.from_numpy(x_eval.astype(np.float32))).squeeze(-1).numpy().astype(np.float64)

    pruner_sound = CertifiedJepaBranchPruner(target_e0=target_e0, epsilon_cert=cert.epsilon_cert, target_tol=valid_tol)
    audit_sound = pruner_sound.audit_batch(pred_eval, h_eval)

    pruner_neg = CertifiedJepaBranchPruner(
        target_e0=target_e0,
        epsilon_cert=cert.epsilon_cert / 10.0,
        target_tol=valid_tol,
    )
    audit_neg = pruner_neg.audit_batch(pred_eval, h_eval)

    return {
        "train_initial_loss": round(initial_loss, 6),
        "train_final_loss": round(final_loss, 6),
        "surrogate_lipschitz_upper": round(cert.surrogate_lipschitz_upper, 6),
        "exact_lipschitz_upper": round(cert.exact_lipschitz_upper, 6),
        "max_grid_residual": round(cert.max_grid_residual, 6),
        "lipschitz_discretization_slack": round(cert.lipschitz_discretization_slack, 6),
        "epsilon_cert": round(cert.epsilon_cert, 6),
        "sound_pruning_eval": {
            "n_branches": audit_sound.n_branches,
            "n_valid": audit_sound.n_valid,
            "n_pruned": audit_sound.n_pruned,
            "pruned_fraction": round(audit_sound.pruned_fraction, 6),
            "false_rejections": audit_sound.false_rejections,
            "certified_zero_false_rejections": audit_sound.certified_zero_false_rejections,
        },
        "negative_control_eps_div_10": {
            "epsilon_used": round(audit_neg.epsilon_used, 6),
            "false_rejections": audit_neg.false_rejections,
        },
    }


def _benchmark_reachy_64d_e8_cache(seed: int = 42) -> dict[str, Any]:
    """Benchmark E8 Voronoi-cell rollout caching on a 64D (8x8 exact E8 blocks) contractive JEPA predictor."""
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    # 64D latent space matching ReachyMiniJEPAWorldModel.LATENT_DIM (8 exact E8 blocks, 0 padding).
    predictor = nn.Sequential(nn.Linear(LATENT_DIM, LATENT_DIM, bias=False), nn.Tanh())
    cbf_head = nn.Linear(LATENT_DIM, 1)
    with torch.no_grad():
        # Contractive spectral radius <= 0.65 so Lipschitz envelope shrinks along rollout horizon.
        q_orth, _ = torch.linalg.qr(torch.randn(LATENT_DIM, LATENT_DIM))
        predictor[0].weight.copy_(0.62 * q_orth)
        cbf_head.weight.fill_(0.0)
        cbf_head.weight[0, 0] = 0.8
        cbf_head.bias.fill_(0.55)

    lip_pred = compute_mlp_lipschitz_upper_bound(predictor)
    lip_head = compute_mlp_lipschitz_upper_bound(cbf_head)

    cache = E8TrajectoryCellCache(
        dim=LATENT_DIM,
        scale=0.08,
        dynamics_lipschitz=lip_pred,
        head_lipschitz=lip_head,
    )

    def step_fn(z: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return predictor(torch.from_numpy(z.astype(np.float32))).numpy().astype(np.float64)

    def margin_fn(z: np.ndarray) -> float:
        with torch.no_grad():
            return float(cbf_head(torch.from_numpy(z.astype(np.float32))).item())

    # Generate 12 anchor clusters with 8 nearby perturbed latent queries each (96 queries total)
    verdict_mismatches = 0
    horizon = 4
    anchors = np_rng.normal(0.0, 0.25, size=(12, LATENT_DIM))
    for anchor in anchors:
        # First query populates cell; subsequent tight perturbations inside same E8 cell hit cache.
        for q_idx in range(8):
            query = anchor if q_idx == 0 else anchor + np_rng.normal(0.0, 0.004, size=LATENT_DIM)
            res = cache.query_or_rollout(query, horizon=horizon, step_fn=step_fn, margin_fn=margin_fn)
            # Independent exact rollout check to prove 0 false safety verdicts
            cur = query.copy()
            exact_safe = True
            for _ in range(horizon):
                cur = step_fn(cur)
                if margin_fn(cur) < 0.0:
                    exact_safe = False
            if res.verdict_safe != exact_safe:
                verdict_mismatches += 1

    st = cache.stats()
    st["verdict_mismatches"] = verdict_mismatches
    st["certified_zero_verdict_mismatches"] = verdict_mismatches == 0
    return st


def run_all_benchmarks() -> dict[str, Any]:
    """Execute the full E8 & frustration bridge benchmark suite and return the receipt payload."""
    rng = np.random.default_rng(20261215)

    # 1. Arithmetic Frustration, 24 Niemeier Euler/Mobius Defects, Leech sigma* & Auto-Dual kappa
    ledger = build_frustration_bridge_ledger(n_max=150, n_exact_dominance=400, cross_check_mpmath=True)

    # 2. HiveMind Certified Interval Compression & Adaptive Selector
    iso_tensor = torch.from_numpy(rng.standard_normal(4096).astype(np.float32))
    sparse_arr = rng.standard_normal(4096).astype(np.float32)
    sparse_arr[rng.random(4096) < 0.88] = 0.0
    sparse_tensor = torch.from_numpy(sparse_arr)

    sel_iso = select_optimal_lattice_for_tensor(iso_tensor, target_bits_per_dim=2.5)
    sel_sparse = select_optimal_lattice_for_tensor(sparse_tensor, target_bits_per_dim=0.8)

    # Negative controls for certified codeword audit
    e8_cert_ok = certify_lattice_quantization_error(iso_tensor[:64], "E8", 0.5)
    rows_64 = iso_tensor[:64].double().numpy().reshape(-1, 8) / 0.5
    c_ok = DECODERS["E8"](rows_64)
    c_bad_member = c_ok.copy()
    c_bad_member[0, 0] += 0.25  # breaks E8 integrality/half-integrality
    neg_non_lattice = certify_quantized_codewords(iso_tensor[:64], "E8", 0.5, c_bad_member)
    c_bad_cell = c_ok.copy()
    c_bad_cell[0, 0] += 2.0  # valid E8 point, but violates covering radius R_cov(E8) = 1.0
    neg_radius = certify_quantized_codewords(iso_tensor[:64], "E8", 0.5, c_bad_cell)

    # 3. JEPA-X Stage-0 Exact-Law Pre-Filter + Certified Interval Pruning
    crash_traj = integrate_elastoplastic_crash_chain(
        masses=np.array([400.0, 400.0]),
        x0_m=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        v0_mps=np.array([[8.0, 0.0, 0.0], [-8.0, 0.0, 0.0]]),
        k_el=2.0e5,
        alpha_hardening=0.15,
        delta_y=0.05,
        dt=2.5e-5,
        steps=400,
    )
    crash_ok = ExactPhysicalLawPreFilter.check_crash_elastoplastic_trajectory(crash_traj)
    decoy_traj = dict(crash_traj)
    decoy_traj["dw_pl"] = -np.abs(np.asarray(crash_traj["dw_pl"])) - 1e-3
    crash_decoy = ExactPhysicalLawPreFilter.check_crash_elastoplastic_trajectory(decoy_traj)

    reachy_ok = ExactPhysicalLawPreFilter.check_reachy_mini_cbf_envelope(np.zeros(9))
    q_bad = np.zeros(9)
    q_bad[5] = MAX_NECK_YAW_DIFF_RAD * 1.4  # violates +/-65 deg coupled neck yaw limit
    reachy_bad = ExactPhysicalLawPreFilter.check_reachy_mini_cbf_envelope(q_bad)

    harmonic_sound = run_harmonic_rational_pruning_benchmark(n_branches=20000, seed=42, eps_divisor=1)
    harmonic_neg = run_harmonic_rational_pruning_benchmark(n_branches=20000, seed=42, eps_divisor=10)
    mlp_ibp_bench = _train_certified_harmonic_mlp(seed=42)

    # 4. JEPA-X E8 Voronoi-Cell Trajectory Grouping & 64D Reachy-Mini Latent Rollout Cache
    grouping_cases = [
        audit_e8_trajectory_grouping(
            case_name="contractive_tanh_L0.9",
            true_lipschitz=0.9,
            claimed_lipschitz=0.9,
            linear_mode=False,
            n_pairs=1000,
            seed=42,
        ),
        audit_e8_trajectory_grouping(
            case_name="neutral_tanh_L1.0",
            true_lipschitz=1.0,
            claimed_lipschitz=1.0,
            linear_mode=False,
            n_pairs=1000,
            seed=43,
        ),
        audit_e8_trajectory_grouping(
            case_name="expanding_tanh_L1.6",
            true_lipschitz=1.6,
            claimed_lipschitz=1.6,
            linear_mode=False,
            n_pairs=1000,
            seed=44,
        ),
        audit_e8_trajectory_grouping(
            case_name="negative_control_linear_true1.6_claimed1.0",
            true_lipschitz=1.6,
            claimed_lipschitz=1.0,
            linear_mode=True,
            n_pairs=1000,
            seed=45,
        ),
    ]
    reachy_cache_bench = _benchmark_reachy_64d_e8_cache(seed=42)

    payload: dict[str, Any] = {
        "schema": "hivemind.e8_frustration_bridge_receipt.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "arithmetic_frustration_bridge": {
            "n_max": ledger["n_max_arithmetic"],
            "total_lattices": ledger["total_lattices"],
            "niemeier_non_eigenform_count": ledger["niemeier_non_eigenform_count"],
            "kill_criteria": ledger["kill_criteria"],
            "epistemic_boundaries": ledger["epistemic_boundaries"],
            "key_lattices": [
                e for e in ledger["entries"] if e["lattice"] in ("A2", "E8", "Leech", "24A1", "3E8", "D24")
            ],
        },
        "hivemind_certified_compression": {
            "isotropic_gaussian_2p5_bpd": {
                "selected_kind": sel_iso.selected_kind,
                "mse_gain_vs_z_pct": round(sel_iso.mse_gain_vs_z_pct, 4),
                "covering_bound_gain_vs_z_pct": round(sel_iso.covering_bound_gain_vs_z_pct, 4),
                "candidates": [
                    {
                        "kind": e.kind,
                        "achieved_rate_bits_per_dim": round(e.achieved_rate_bits_per_dim, 4),
                        "relative_mse": round(e.relative_mse, 6),
                        "certified": e.certified,
                    }
                    for e in sel_iso.evaluations
                ],
            },
            "sparse_88pct_zeros_0p8_bpd": {
                "selected_kind": sel_sparse.selected_kind,
                "mse_gain_vs_z_pct": round(sel_sparse.mse_gain_vs_z_pct, 4),
                "candidates": [
                    {
                        "kind": e.kind,
                        "achieved_rate_bits_per_dim": round(e.achieved_rate_bits_per_dim, 4),
                        "relative_mse": round(e.relative_mse, 6),
                        "certified": e.certified,
                    }
                    for e in sel_sparse.evaluations
                ],
            },
            "codeword_certification_controls": {
                "valid_e8_certified": e8_cert_ok.certified,
                "negative_non_lattice_rejected": (not neg_non_lattice.certified)
                and neg_non_lattice.violation_reason == "non_lattice_codeword",
                "negative_radius_violation_rejected": (not neg_radius.certified)
                and neg_radius.violation_reason == "covering_radius_exceeded",
            },
        },
        "jepax_certified_pruning": {
            "stage0_exact_laws": {
                "crash_valid_passed": crash_ok.passed,
                "crash_negative_dissipation_rejected": not crash_decoy.passed,
                "reachy_neutral_cbf_passed": reachy_ok.passed,
                "reachy_neck_yaw_violation_rejected": not reachy_bad.passed,
            },
            "harmonic_exact_rational_20k": {
                "n_branches": harmonic_sound.n_branches,
                "n_valid": harmonic_sound.n_valid,
                "n_pruned": harmonic_sound.n_pruned,
                "pruned_fraction": round(harmonic_sound.pruned_fraction, 6),
                "false_rejections": harmonic_sound.false_rejections,
                "negative_control_eps_div_10_false_rejections": harmonic_neg.false_rejections,
            },
            "real_pytorch_mlp_ibp_certified": mlp_ibp_bench,
        },
        "jepax_e8_trajectory_clustering": {
            "grouping_audits": [
                {
                    "case_name": g.case_name,
                    "true_lipschitz": g.true_lipschitz,
                    "claimed_lipschitz": g.claimed_lipschitz,
                    "n_pairs": g.n_pairs,
                    "violations": g.violations,
                    "worst_measured_to_bound_ratio": round(g.worst_measured_to_bound_ratio, 6),
                    "passed": g.passed,
                }
                for g in grouping_cases
            ],
            "reachy_64d_e8_rollout_cache": reachy_cache_bench,
        },
    }

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E8 & frustration bridge benchmarks and seal receipt.")
    parser.add_argument("--output", type=Path, default=DEFAULT_RECEIPT_PATH)
    args = parser.parse_args()

    receipt = run_all_benchmarks()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote sealed receipt to {args.output} (sha256={receipt['receipt_sha256'][:16]}...)")
    print(json.dumps(receipt["arithmetic_frustration_bridge"]["kill_criteria"], indent=2))
    print(json.dumps(receipt["hivemind_certified_compression"], indent=2))
    print(json.dumps(receipt["jepax_certified_pruning"], indent=2))
    print(json.dumps(receipt["jepax_e8_trajectory_clustering"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
