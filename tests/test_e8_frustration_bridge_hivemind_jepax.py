# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Comprehensive tests for the E8 & Frustration Bridge across HiveMind and JEPA-X."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import pytest
import torch
import torch.nn as nn

import hivemind.compress as compress_pkg
import hivemind.jepa as jepa_pkg
from hivemind.compress.certified_lattice_bridge import (
    COVERING_RADIUS_REFERENCE,
    NIEMEIER_LATTICE_SPECS,
    Interval,
    build_frustration_bridge_ledger,
    certify_lattice_quantization_error,
    certify_quantized_codewords,
    compute_auto_dual_curvature,
    compute_ramanujan_tau,
    covering_radius,
    dirichlet_inverse_exact,
    interval_l2_norm,
    measure_euler_and_mobius_defects,
    select_optimal_lattice_for_tensor,
    theta_coefficients_exact,
)
from hivemind.compress.lattice_quantizer import DECODERS
from hivemind.jepa.certified_e8_jepa_pruning import (
    CertifiedJepaBranchPruner,
    E8TrajectoryCellCache,
    ExactPhysicalLawPreFilter,
    audit_e8_trajectory_grouping,
    certify_surrogate_error_on_compact_box,
    compute_linear_spectral_norm_upper,
    compute_mlp_lipschitz_upper_bound,
    margin_enforced_jepa_energy_loss,
    propagate_mlp_intervals,
    run_harmonic_rational_pruning_benchmark,
)
from hivemind.jepa.crash_elastoplastic_oracle import integrate_elastoplastic_crash_chain
from hivemind.jepa.reachy_mini_jepa import LATENT_DIM, MAX_NECK_YAW_DIFF_RAD, ReachyMiniJEPAWorldModel

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = (
    REPO_ROOT / "artifacts" / "experiments" / "E_E8_BRIDGE_HIVEMIND_JEPAX_RECEIPT_2026-12-15.json"
)


# ---------------------------------------------------------------------------
# 1. Sound Outward-Rounded Interval Arithmetic
# ---------------------------------------------------------------------------


def test_interval_arithmetic_soundness_and_validation() -> None:
    a = Interval(1.0, 2.0)
    b = Interval(-3.0, 4.0)
    assert a.width == 1.0
    assert a.contains(1.5)
    assert not a.contains(2.5)
    assert Interval(0.0, 1.0).disjoint_from(Interval(2.0, 3.0))
    assert not a.disjoint_from(b)

    s = a + b
    assert s.lo <= -2.0 and s.hi >= 6.0
    d = a - b
    assert d.lo <= -3.0 and d.hi >= 5.0
    p = a * b
    assert p.lo <= -6.0 and p.hi >= 8.0
    q = a.div_positive(Interval(2.0, 4.0))
    assert q.lo <= 0.25 and q.hi >= 1.0

    # Square covering 0 vs strictly positive/negative
    sq_zero = b.square()
    assert sq_zero.lo == 0.0 and sq_zero.hi >= 16.0
    sq_pos = a.square()
    assert sq_pos.lo <= 1.0 and sq_pos.hi >= 4.0
    assert Interval(-2.0, -1.0).square().lo <= 1.0

    # Sqrt including zero endpoints
    assert Interval(0.0, 0.0).sqrt() == Interval(0.0, 0.0)
    rt = Interval(4.0, 9.0).sqrt()
    assert rt.lo <= 2.0 and rt.hi >= 3.0

    # Exact rational enclosure for dyadic, under-approx, and over-approx rationals
    iv_exact = Interval.from_rational(Fraction(1, 2))
    assert iv_exact.lo == 0.5 and iv_exact.hi == 0.5
    for num, den in ((1, 3), (2, 3), (65520, 691)):
        frac = Fraction(num, den)
        iv = Interval.from_rational(frac)
        assert Fraction(iv.lo) <= frac <= Fraction(iv.hi)

    # Monotone negative power
    pow_iv = Interval(2.0, 3.0).pow_neg_int_base(2)
    assert pow_iv.lo <= 0.125 and pow_iv.hi >= 0.25

    # Interval L2 norm
    l2 = interval_l2_norm(np.array([3.0, 0.0]), np.array([0.0, 4.0]))
    assert l2.lo <= 5.0 <= l2.hi

    # Validation / error branches
    with pytest.raises(ValueError):
        Interval(2.0, 1.0)
    with pytest.raises(ValueError):
        Interval(float("nan"), 1.0)
    with pytest.raises(ValueError):
        Interval(True, 2.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        a.div_positive(Interval(-1.0, 2.0))
    with pytest.raises(ValueError):
        Interval(-2.0, -1.0).sqrt()
    with pytest.raises(ValueError):
        a.pow_neg_int_base(1)
    with pytest.raises(ValueError):
        interval_l2_norm(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        interval_l2_norm(np.array([float("inf")]), np.array([0.0]))
    with pytest.raises(OverflowError):
        Interval.from_rational(Fraction(10**400, 1))
    with pytest.raises(ValueError):
        Interval(1.0, 1e308) + Interval(1.0, 1e308)


# ---------------------------------------------------------------------------
# 2. Certified Interval Lattice Compression & Adaptive Selector
# ---------------------------------------------------------------------------


def test_certified_lattice_compression_and_negative_controls() -> None:
    assert covering_radius("E8") == 1.0
    assert math.isclose(covering_radius("Z"), math.sqrt(2.0))
    assert math.isclose(covering_radius("Z", block=4), 1.0)
    assert math.isclose(covering_radius("A2"), 1.0 / math.sqrt(3.0))
    assert COVERING_RADIUS_REFERENCE["E8"] < COVERING_RADIUS_REFERENCE["Z"]

    rng = np.random.default_rng(123)
    vec = torch.from_numpy(rng.standard_normal(50).astype(np.float32))  # exercises padding on Z/E8/A2
    for kind in ("Z", "A2", "E8"):
        cert = certify_lattice_quantization_error(vec, kind, 0.45)
        assert cert.certified is True
        assert cert.violation_reason is None
        assert cert.all_codewords_valid is True
        assert cert.max_block_error_upper <= cert.theoretical_block_bound
        assert cert.global_l2_error_hi <= cert.global_l2_theoretical_bound

    # Negative controls: tampered off-lattice codeword & wrong-cell covering-radius violation
    vec_16 = torch.from_numpy(rng.standard_normal(16).astype(np.float32))
    rows = vec_16.double().numpy().reshape(-1, 8) / 0.5
    c_e8 = DECODERS["E8"](rows)

    c_non_lattice = c_e8.copy()
    c_non_lattice[0, 0] += 0.25
    neg_member = certify_quantized_codewords(vec_16, "E8", 0.5, c_non_lattice)
    assert neg_member.certified is False
    assert neg_member.violation_reason == "non_lattice_codeword"
    assert neg_member.all_codewords_valid is False

    c_far_cell = c_e8.copy()
    c_far_cell[0, 0] += 2.0  # valid E8 point, but exceeds covering radius 1.0
    neg_radius = certify_quantized_codewords(vec_16, "E8", 0.5, c_far_cell)
    assert neg_radius.certified is False
    assert neg_radius.violation_reason == "covering_radius_exceeded"
    assert neg_radius.all_codewords_valid is True

    # Invalid inputs coverage
    with pytest.raises(KeyError):
        covering_radius("Leech")
    with pytest.raises(ValueError):
        covering_radius("Z", block=0)
    with pytest.raises(ValueError):
        covering_radius("E8", block=4)
    with pytest.raises(KeyError):
        certify_lattice_quantization_error(vec_16, "BAD", 0.5)
    with pytest.raises(ValueError):
        certify_lattice_quantization_error(vec_16, "E8", -1.0)
    with pytest.raises(ValueError):
        certify_lattice_quantization_error(torch.tensor([True, False]), "Z", 0.5)
    with pytest.raises(ValueError):
        certify_lattice_quantization_error(torch.tensor([float("nan")]), "Z", 0.5)
    with pytest.raises(ValueError):
        certify_lattice_quantization_error(vec_16, "E8", 0.5, block=4)
    with pytest.raises(KeyError):
        certify_quantized_codewords(vec_16, "BAD", 0.5, c_e8)
    with pytest.raises(ValueError):
        certify_quantized_codewords(vec_16, "E8", 0.0, c_e8)
    with pytest.raises(ValueError):
        certify_quantized_codewords(torch.tensor([True]), "Z", 0.5, np.zeros((1, 8)))
    with pytest.raises(ValueError):
        certify_quantized_codewords(torch.tensor([]), "Z", 0.5, np.zeros((1, 8)))
    with pytest.raises(ValueError):
        certify_quantized_codewords(vec_16, "E8", 0.5, c_e8, block=4)
    with pytest.raises(ValueError):
        certify_quantized_codewords(vec_16, "Z", 0.5, c_e8, block=0)
    with pytest.raises(ValueError):
        certify_quantized_codewords(vec_16, "E8", 0.5, np.zeros((1, 8)))


def test_adaptive_lattice_selector_switches_between_e8_and_z() -> None:
    rng = np.random.default_rng(77)
    iso = torch.from_numpy(rng.standard_normal(2048).astype(np.float32))
    sel_iso = select_optimal_lattice_for_tensor(iso, target_bits_per_dim=2.5)
    assert sel_iso.selected_kind == "E8"
    assert sel_iso.mse_gain_vs_z_pct > 10.0
    assert sel_iso.covering_bound_gain_vs_z_pct > 25.0

    sparse_arr = rng.standard_normal(2048).astype(np.float32)
    sparse_arr[rng.random(2048) < 0.88] = 0.0
    sel_sparse = select_optimal_lattice_for_tensor(torch.from_numpy(sparse_arr), target_bits_per_dim=0.8)
    assert sel_sparse.selected_kind == "Z"

    # Zero tensor exercises fallback scale when target_bits_per_dim is unreachable
    zeros = torch.zeros(32, dtype=torch.float32)
    sel_zero = select_optimal_lattice_for_tensor(zeros, target_bits_per_dim=2.5, candidates=("A2", "E8"))
    assert sel_zero.mse_gain_vs_z_pct == 0.0
    assert sel_zero.covering_bound_gain_vs_z_pct == 0.0

    with pytest.raises(ValueError):
        select_optimal_lattice_for_tensor(torch.tensor([True]))
    with pytest.raises(ValueError):
        select_optimal_lattice_for_tensor(torch.tensor([float("nan")]))
    with pytest.raises(ValueError):
        select_optimal_lattice_for_tensor(iso, candidates=())
    with pytest.raises(KeyError):
        select_optimal_lattice_for_tensor(iso, candidates=("UNKNOWN",))


# ---------------------------------------------------------------------------
# 3. Exact Arithmetic Frustration, 24 Niemeier Defects, Leech sigma* & kappa
# ---------------------------------------------------------------------------


def test_ramanujan_tau_theta_and_mobius_euler_kill_criteria() -> None:
    assert len(NIEMEIER_LATTICE_SPECS) == 24
    tau = compute_ramanujan_tau(12)
    assert tau[1:7] == [1, -24, 252, -1472, 4830, -6048]
    assert tau[6] == tau[2] * tau[3]  # Ramanujan tau is multiplicative!

    a_a2 = theta_coefficients_exact("A2", 12)
    assert a_a2[:7] == [1, 6, 0, 6, 6, 0, 0]
    a_e8 = theta_coefficients_exact("E8", 6)
    assert a_e8[:4] == [1, 240, 2160, 6720]
    a_leech = theta_coefficients_exact("Leech", 4)
    assert a_leech == [1, 0, 196560, 16773120, 398034000]

    # Exact Dirichlet inverse convolution identity sum_{d|n} f(d) mu(n/d) == [n == 1]
    seq_e8 = [Fraction(0)] + [Fraction(a_e8[n], 240) for n in range(1, 7)]
    mu_e8 = dirichlet_inverse_exact(seq_e8)
    for n in range(1, 7):
        conv = sum(seq_e8[d] * mu_e8[n // d] for d in range(1, n + 1) if n % d == 0)
        assert conv == (Fraction(1) if n == 1 else Fraction(0))

    # Kill test (§4 bis): exact 0 for A2 & E8; strictly > 0 for Leech & all 23 rooted Niemeier lattices
    for eig_name in ("A2", "E8"):
        rep = measure_euler_and_mobius_defects(eig_name, n_max=48)
        assert rep.is_exact_hecke_eigenform_up_to_n is True
        assert rep.euler_defect_max_abs_str == "0"
        assert rep.euler_defect_max_rel == 0.0
        assert rep.mobius_defect_max_rel == 0.0
        assert rep.dirichlet_invertible_unshifted is True

    rep_leech = measure_euler_and_mobius_defects("Leech", n_max=36)
    assert rep_leech.dirichlet_invertible_unshifted is False
    assert rep_leech.is_exact_hecke_eigenform_up_to_n is False
    assert rep_leech.euler_defect_max_rel > 0.0
    assert rep_leech.mobius_defect_max_rel > 0.0

    for name, _, _, n_roots in NIEMEIER_LATTICE_SPECS:
        if name == "Leech":
            continue
        rep = measure_euler_and_mobius_defects(name, n_max=18)
        assert rep.a1_exact == n_roots
        assert rep.dirichlet_invertible_unshifted is True
        assert rep.is_exact_hecke_eigenform_up_to_n is False
        assert rep.euler_defect_max_rel > 0.0
        assert rep.mobius_defect_max_rel > 0.0

    # Error handling
    with pytest.raises(ValueError):
        compute_ramanujan_tau(0)
    with pytest.raises(ValueError):
        theta_coefficients_exact("E8", 0)
    with pytest.raises(KeyError):
        theta_coefficients_exact("D4", 10)
    with pytest.raises(ValueError):
        dirichlet_inverse_exact([Fraction(0)])
    with pytest.raises(ValueError):
        dirichlet_inverse_exact([Fraction(0), Fraction(0), Fraction(1)])
    with pytest.raises(ValueError):
        measure_euler_and_mobius_defects("E8", n_max=4)


def test_auto_dual_curvature_and_bridge_ledger() -> None:
    c_e8 = compute_auto_dual_curvature("E8", precision_digits=45, n_terms=36)
    assert c_e8.max_evenness_error < 1e-39
    assert c_e8.first_derivative_abs_at_zero < 1e-39
    assert math.isclose(c_e8.kappa_indicative, 6.982113249, rel_tol=1e-7)

    c_leech = compute_auto_dual_curvature("Leech", precision_digits=45, n_terms=36)
    assert c_leech.max_evenness_error < 1e-39
    assert math.isclose(c_leech.kappa_indicative, 41.471773817, rel_tol=1e-7)

    c_a2 = compute_auto_dual_curvature("A2", precision_digits=45, n_terms=48)
    assert c_a2.level == 3
    assert c_a2.max_evenness_error < 1e-35
    assert math.isclose(c_a2.kappa_indicative, 1.07187903, rel_tol=1e-6)

    with pytest.raises(KeyError):
        compute_auto_dual_curvature("NO_SUCH_LATTICE")

    # Bridge ledger + interval Leech sigma* + mpmath cross-check
    ledger = build_frustration_bridge_ledger(n_max=30, n_exact_dominance=60, cross_check_mpmath=True)
    assert ledger["total_lattices"] == 26
    assert ledger["niemeier_non_eigenform_count"] == 24
    kc = ledger["kill_criteria"]
    assert kc["mobius_euler_eigenform_separation_passed"] is True
    assert kc["leech_sigma_star_interval_cross_check_passed"] is True
    assert kc["leech_sigma_star_discrepancy"] < 1e-6
    assert 13.40 < kc["leech_sigma_star_ieee_ub"] < 13.50

    with pytest.raises(ValueError):
        compress_pkg.build_frustration_bridge_ledger(n_max=30, n_exact_dominance=5)


# ---------------------------------------------------------------------------
# 4. JEPA-X Stage-0 Exact-Law Pre-Filter, MLP IBP & Certified Branch Pruning
# ---------------------------------------------------------------------------


def test_stage0_exact_law_prefilter_harmonic_crash_and_reachy() -> None:
    ok_h = ExactPhysicalLawPreFilter.check_harmonic_energy_rational(
        Fraction(3, 5), Fraction(4, 5), Fraction(1, 2)
    )
    assert ok_h.passed is True
    assert ok_h.margin == 0.0

    bad_h = ExactPhysicalLawPreFilter.check_harmonic_energy_rational(
        Fraction(1, 1), Fraction(1, 1), Fraction(1, 2), tol=Fraction(1, 10)
    )
    assert bad_h.passed is False
    assert bad_h.margin < 0.0

    with pytest.raises(ValueError):
        ExactPhysicalLawPreFilter.check_harmonic_energy_rational(
            Fraction(0), Fraction(0), Fraction(0), tol=Fraction(-1)
        )

    traj = integrate_elastoplastic_crash_chain(
        masses=np.array([400.0, 400.0]),
        x0_m=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        v0_mps=np.array([[8.0, 0.0, 0.0], [-8.0, 0.0, 0.0]]),
        k_el=2.0e5,
        alpha_hardening=0.15,
        delta_y=0.05,
        dt=2.5e-5,
        steps=120,
    )
    assert ExactPhysicalLawPreFilter.check_crash_elastoplastic_trajectory(traj).passed is True
    decoy = dict(traj)
    decoy["dw_pl"] = np.full_like(traj["dw_pl"], -0.05)
    assert ExactPhysicalLawPreFilter.check_crash_elastoplastic_trajectory(decoy).passed is False

    assert ExactPhysicalLawPreFilter.check_reachy_mini_cbf_envelope(np.zeros(9)).passed is True
    q_bad = np.zeros(9)
    q_bad[5] = MAX_NECK_YAW_DIFF_RAD * 1.3
    assert ExactPhysicalLawPreFilter.check_reachy_mini_cbf_envelope(q_bad).passed is False


def test_mlp_ibp_soundness_across_all_activations_and_reachy_world_model() -> None:
    torch.manual_seed(7)
    mlp = nn.Sequential(
        nn.Linear(4, 6),
        nn.ReLU(),
        nn.Linear(6, 6),
        nn.Tanh(),
        nn.Linear(6, 6),
        nn.Sigmoid(),
        nn.Linear(6, 6),
        nn.GELU(),
        nn.Linear(6, 6),
        nn.SiLU(),
        nn.Identity(),
        nn.Linear(6, 2, bias=False),
    )
    mlp.eval()

    lip = compute_mlp_lipschitz_upper_bound(mlp)
    assert lip > 0.0 and math.isfinite(lip)

    # Box deliberately wide enough to span GELU min (-0.752) and SiLU min (-1.278)
    lo = np.array([-2.0, -2.0, -2.0, -2.0])
    hi = np.array([2.0, 2.0, 2.0, 2.0])
    out_lo, out_hi = propagate_mlp_intervals(mlp, lo, hi)
    assert out_lo.shape == (2,) and out_hi.shape == (2,)
    assert np.all(out_lo <= out_hi)

    # Verify 100% soundness on 200 random interior samples
    rng = np.random.default_rng(11)
    samples = rng.uniform(lo, hi, size=(200, 4))
    with torch.no_grad():
        ys = mlp(torch.from_numpy(samples.astype(np.float32))).numpy().astype(np.float64)
    assert np.all(ys >= out_lo[None, :] - 1e-6)
    assert np.all(ys <= out_hi[None, :] + 1e-6)

    # Real ReachyMiniJEPAWorldModel predictor & cbf_head Lipschitz + 2D IBP
    wm = ReachyMiniJEPAWorldModel()
    wm.eval()
    assert compute_mlp_lipschitz_upper_bound(wm.predictor) > 0.0
    assert compute_mlp_lipschitz_upper_bound(wm.cbf_head) > 0.0
    p_lo, p_hi = propagate_mlp_intervals(wm.cbf_head, -0.5 * np.ones((3, LATENT_DIM)), 0.5 * np.ones((3, LATENT_DIM)))
    assert p_lo.shape == (3, 1) and np.all(p_lo <= p_hi)

    # Error handling
    with pytest.raises(ValueError):
        compute_linear_spectral_norm_upper(torch.zeros(4))
    with pytest.raises(TypeError):
        compute_mlp_lipschitz_upper_bound(nn.Sequential(nn.Dropout(0.1)))
    with pytest.raises(TypeError):
        propagate_mlp_intervals(nn.Sequential(nn.Dropout(0.1)), lo, hi)
    with pytest.raises(ValueError):
        propagate_mlp_intervals(mlp, lo[:3], hi)
    with pytest.raises(ValueError):
        propagate_mlp_intervals(mlp, np.array([float("nan")] * 4), hi)
    with pytest.raises(ValueError):
        propagate_mlp_intervals(mlp, hi, lo)


def test_certified_pruner_surrogate_cert_and_margin_loss() -> None:
    # Exact rational harmonic benchmark + negative control
    sound = run_harmonic_rational_pruning_benchmark(n_branches=2500, seed=42, eps_divisor=1)
    assert sound.false_rejections == 0
    assert sound.certified_zero_false_rejections is True
    assert sound.pruned_fraction > 0.25

    neg = run_harmonic_rational_pruning_benchmark(n_branches=2500, seed=42, eps_divisor=10)
    assert neg.false_rejections > 0
    assert neg.certified_zero_false_rejections is False

    # Train compact PyTorch surrogate with margin_enforced_jepa_energy_loss & certify on compact box
    torch.manual_seed(9)
    model = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))
    rng = np.random.default_rng(9)
    x_tr = torch.from_numpy(rng.uniform(-0.5, 0.5, size=(400, 2)).astype(np.float32))
    y_tr = 0.5 * (x_tr[:, 0] ** 2 + x_tr[:, 1] ** 2)
    vmask = torch.abs(y_tr - 0.1) <= 0.01

    opt = torch.optim.Adam(model.parameters(), lr=2e-2)
    loss0 = float(
        margin_enforced_jepa_energy_loss(
            model(x_tr).squeeze(-1), y_tr, target_e0=0.1, valid_mask=vmask, target_epsilon=0.04, valid_tol=0.01
        ).item()
    )
    for _ in range(120):
        opt.zero_grad()
        loss = margin_enforced_jepa_energy_loss(
            model(x_tr).squeeze(-1), y_tr, target_e0=0.1, valid_mask=vmask, target_epsilon=0.04, valid_tol=0.01
        )
        loss.backward()
        opt.step()
    assert float(loss.item()) < loss0

    cert = certify_surrogate_error_on_compact_box(
        model,
        lambda pts: 0.5 * (pts[:, 0] ** 2 + pts[:, 1] ** 2),
        box_lo=(-0.5, -0.5),
        box_hi=(0.5, 0.5),
        exact_lipschitz_upper=math.sqrt(0.5),
        grid_points_per_dim=41,
    )
    assert cert.epsilon_cert > 0.0
    pruner = CertifiedJepaBranchPruner(target_e0=0.1, epsilon_cert=cert.epsilon_cert, target_tol=0.01)
    x_ev = rng.uniform(-0.5, 0.5, size=(500, 2))
    y_ev = 0.5 * (x_ev[:, 0] ** 2 + x_ev[:, 1] ** 2)
    with torch.no_grad():
        p_ev = model(torch.from_numpy(x_ev.astype(np.float32))).squeeze(-1).numpy().astype(np.float64)
    audit = pruner.audit_batch(p_ev, y_ev)
    assert audit.false_rejections == 0
    assert audit.certified_zero_false_rejections is True

    # Validation checks
    with pytest.raises(ValueError):
        CertifiedJepaBranchPruner(float("nan"), 0.1)
    with pytest.raises(ValueError):
        CertifiedJepaBranchPruner(0.1, -0.1)
    with pytest.raises(ValueError):
        CertifiedJepaBranchPruner(0.1, 0.1, target_tol=-1.0)
    with pytest.raises(ValueError):
        pruner.audit_batch(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        run_harmonic_rational_pruning_benchmark(n_branches=2)
    with pytest.raises(ValueError):
        certify_surrogate_error_on_compact_box(model, lambda pts: pts[:, 0], (0.0,), (1.0, 2.0), exact_lipschitz_upper=1.0)
    with pytest.raises(ValueError):
        certify_surrogate_error_on_compact_box(model, lambda pts: pts[:, 0], (1.0, 0.0), (0.0, 1.0), exact_lipschitz_upper=1.0)
    with pytest.raises(ValueError):
        certify_surrogate_error_on_compact_box(model, lambda pts: pts[:, 0], (0.0, 0.0), (1.0, 1.0), exact_lipschitz_upper=1.0, grid_points_per_dim=1)
    with pytest.raises(ValueError):
        certify_surrogate_error_on_compact_box(model, lambda pts: pts[:, 0], (0.0, 0.0), (1.0, 1.0), exact_lipschitz_upper=-1.0)
    with pytest.raises(ValueError):
        margin_enforced_jepa_energy_loss(torch.zeros(2), torch.zeros(2), target_e0=0.0, valid_mask=torch.ones(2), target_epsilon=-0.1)
    with pytest.raises(ValueError):
        margin_enforced_jepa_energy_loss(torch.zeros(2), torch.zeros(3), target_e0=0.0, valid_mask=torch.ones(2), target_epsilon=0.1)


# ---------------------------------------------------------------------------
# 5. JEPA-X E8 Voronoi-Cell Trajectory Clustering & Rollout Cache
# ---------------------------------------------------------------------------


def test_e8_trajectory_cell_cache_reuse_fallback_and_grouping_audits() -> None:
    # Non-multiple-of-8 padding check (dim=10 -> 2 E8 blocks)
    cache = E8TrajectoryCellCache(dim=10, scale=0.1, dynamics_lipschitz=0.5, head_lipschitz=1.0)
    assert cache.n_e8_blocks == 2
    assert cache.cell_diameter_bound() >= 2.0 * 0.1 * math.sqrt(2.0)

    step_fn = lambda x: 0.5 * x
    # First query populates cell with large positive margin (+1.0 -> safe)
    x0 = np.zeros(10)
    r0 = cache.query_or_rollout(x0, horizon=3, step_fn=step_fn, margin_fn=lambda x: 1.0 - float(np.linalg.norm(x)))
    assert r0.cache_hit is False and r0.reused_safely is False and r0.verdict_safe is True

    # Nearby query in same E8 cell reuses cached rollout safely!
    r1 = cache.query_or_rollout(x0 + 0.005, horizon=3, step_fn=step_fn, margin_fn=lambda x: 1.0 - float(np.linalg.norm(x)))
    assert r1.cache_hit is True and r1.reused_safely is True and r1.verdict_safe is True

    # Unsafe cached cell (negative margin) reuses unsafe verdict accurately
    cache_unsafe = E8TrajectoryCellCache(dim=8, scale=0.1, dynamics_lipschitz=0.5, head_lipschitz=1.0)
    z0 = np.zeros(8)
    cache_unsafe.query_or_rollout(z0, horizon=2, step_fn=step_fn, margin_fn=lambda x: -1.0)
    ru = cache_unsafe.query_or_rollout(z0 + 0.002, horizon=2, step_fn=step_fn, margin_fn=lambda x: -1.0)
    assert ru.reused_safely is True and ru.verdict_safe is False

    # Loose-bound fallback when margin is smaller than propagated Lipschitz error
    cache_loose = E8TrajectoryCellCache(dim=8, scale=0.2, dynamics_lipschitz=1.5, head_lipschitz=2.0)
    cache_loose.query_or_rollout(z0, horizon=3, step_fn=lambda x: 1.2 * x, margin_fn=lambda x: 0.001)
    rf = cache_loose.query_or_rollout(z0 + 0.02, horizon=3, step_fn=lambda x: 1.2 * x, margin_fn=lambda x: 0.001)
    assert rf.cache_hit is True and rf.reused_safely is False
    st = cache_loose.stats()
    assert st["fallbacks_loose_bound"] == 1
    assert st["reuse_rate"] == 0.0

    # Grouping audits (§4 sexies): contractive/neutral/expanding pass; linear negative control fails!
    g_ok = audit_e8_trajectory_grouping(
        case_name="contractive", true_lipschitz=0.9, claimed_lipschitz=0.9, linear_mode=False, n_pairs=150, seed=1
    )
    assert g_ok.passed is True and g_ok.violations == 0

    g_neg = audit_e8_trajectory_grouping(
        case_name="neg_linear", true_lipschitz=1.6, claimed_lipschitz=1.0, linear_mode=True, n_pairs=150, seed=2
    )
    assert g_neg.passed is False and g_neg.violations > 0

    # Validation checks
    with pytest.raises(ValueError):
        E8TrajectoryCellCache(dim=0, scale=0.1, dynamics_lipschitz=0.5)
    with pytest.raises(ValueError):
        E8TrajectoryCellCache(dim=8, scale=0.0, dynamics_lipschitz=0.5)
    with pytest.raises(ValueError):
        E8TrajectoryCellCache(dim=8, scale=0.1, dynamics_lipschitz=-0.1)
    with pytest.raises(ValueError):
        E8TrajectoryCellCache(dim=8, scale=0.1, dynamics_lipschitz=0.5, head_lipschitz=-1.0)
    with pytest.raises(ValueError):
        cache.step_deviation_bound(-1)
    with pytest.raises(ValueError):
        cache.quantize_to_e8_cell(np.zeros(5))
    with pytest.raises(ValueError):
        cache.query_or_rollout(x0, horizon=0, step_fn=step_fn, margin_fn=lambda x: 1.0)


# ---------------------------------------------------------------------------
# 6. Lazy Exports, Sealed Receipt Integrity & Zero-Private-Token Hygiene
# ---------------------------------------------------------------------------


def test_jepa_lazy_exports_and_sealed_receipt_integrity() -> None:
    assert hasattr(jepa_pkg, "E8TrajectoryCellCache")
    assert hasattr(jepa_pkg, "CertifiedJepaBranchPruner")
    assert hasattr(compress_pkg, "select_optimal_lattice_for_tensor")

    assert RECEIPT_PATH.is_file(), f"Missing sealed receipt: {RECEIPT_PATH}"
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    expected_sha = data.pop("receipt_sha256")
    actual_sha = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert actual_sha == expected_sha

    kc = data["arithmetic_frustration_bridge"]["kill_criteria"]
    assert kc["mobius_euler_eigenform_separation_passed"] is True
    assert kc["leech_sigma_star_interval_cross_check_passed"] is True

    comp = data["hivemind_certified_compression"]
    assert comp["isotropic_gaussian_2p5_bpd"]["selected_kind"] == "E8"
    assert comp["sparse_88pct_zeros_0p8_bpd"]["selected_kind"] == "Z"
    assert all(comp["codeword_certification_controls"].values())

    pr = data["jepax_certified_pruning"]
    assert all(pr["stage0_exact_laws"].values())
    assert pr["harmonic_exact_rational_20k"]["false_rejections"] == 0
    assert pr["harmonic_exact_rational_20k"]["negative_control_eps_div_10_false_rejections"] > 0
    assert pr["real_pytorch_mlp_ibp_certified"]["sound_pruning_eval"]["false_rejections"] == 0

    cl = data["jepax_e8_trajectory_clustering"]
    audits = {a["case_name"]: a for a in cl["grouping_audits"]}
    assert audits["contractive_tanh_L0.9"]["violations"] == 0
    assert audits["neutral_tanh_L1.0"]["violations"] == 0
    assert audits["expanding_tanh_L1.6"]["violations"] == 0
    assert audits["negative_control_linear_true1.6_claimed1.0"]["violations"] > 0
    assert cl["reachy_64d_e8_rollout_cache"]["certified_zero_verdict_mismatches"] is True
    assert cl["reachy_64d_e8_rollout_cache"]["certified_reuses"] > 0

    # Zero private tokens across all newly added files
    forbidden = re.compile(
        "|".join(
            [
                "veri" + "dial",
                r"\bsun" + r"dial\b",
                "optimal_" + "energy",
                "optimalenergy" + "ai",
                "optimal_" + "universality",
                "SocrateAI-" + "Numerica",
                "numerica" + "_repo",
                "runux-ai" + "-runtime",
                "brouillon de travail",
            ]
        ),
        re.IGNORECASE,
    )
    new_files = [
        REPO_ROOT / "src" / "hivemind" / "compress" / "certified_lattice_bridge.py",
        REPO_ROOT / "src" / "hivemind" / "jepa" / "certified_e8_jepa_pruning.py",
        REPO_ROOT / "scripts" / "run_e8_bridge_benchmarks.py",
        RECEIPT_PATH,
    ]
    for path in new_files:
        text = path.read_text(encoding="utf-8")
        assert forbidden.findall(text) == [], f"Private token found in {path}"
