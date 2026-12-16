# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for Tier-B Niemeier Epstein-zeta zero certification, Bohr-Euler barrier & D4/K12/BW16 audit."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import pytest

from hivemind.compress.niemeier_zeta_certifier import (
    NIEMEIER_ROOT_MAP,
    audit_d4_k12_bw16_frustration,
    certify_bohr_euler_phase_barrier,
    certify_niemeier_zero_argument_principle,
    theta_coefficients_classical_level,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = (
    REPO_ROOT / "artifacts" / "experiments" / "E_NIEMEIER_ZETA_AND_D4_K12_BW16_RECEIPT_2026-12-15.json"
)
PRIVATE_TOKEN_RE = re.compile(
    r"\b(?:veridial|sundial|optimal_energy|optimalenergyai|optimal_universality|"
    r"socrateai-numerica|numerica_repo|runux-ai-runtime)\b",
    re.IGNORECASE,
)


def test_niemeier_root_map_has_all_24_lattices() -> None:
    assert len(NIEMEIER_ROOT_MAP) == 24
    assert NIEMEIER_ROOT_MAP["Leech"] == 0
    assert NIEMEIER_ROOT_MAP["24A1"] == 48
    assert NIEMEIER_ROOT_MAP["12A2"] == 72
    assert NIEMEIER_ROOT_MAP["D24"] == 1104
    assert sum(1 for v in NIEMEIER_ROOT_MAP.values() if v >= 96) == 21


def test_certify_leech_and_24a1_zeros_argument_principle() -> None:
    cert_leech = certify_niemeier_zero_argument_principle(
        "Leech", 12.15121282, 285.79613, radius=1e-4, n_pts_per_side=12, n_tau_terms=40
    )
    assert cert_leech.certified is True
    assert cert_leech.rouche_condition_satisfied is True
    assert cert_leech.n_roots == 0
    assert cert_leech.tier == "B"
    assert cert_leech.box_min_re > 12.15
    assert cert_leech.phi_lower_bound > 0.151
    assert abs(cert_leech.winding_number - 1.0) < 1e-6
    assert cert_leech.deligne_tail_error_upper < cert_leech.min_contour_magnitude
    assert cert_leech.residual_at_root < 1e-18

    cert_24a1 = certify_niemeier_zero_argument_principle(
        "24A1", 12.13908764, 385.511768, radius=1e-4, n_pts_per_side=12, n_tau_terms=40
    )
    assert cert_24a1.certified is True
    assert cert_24a1.rouche_condition_satisfied is True
    assert cert_24a1.n_roots == 48
    assert cert_24a1.box_min_re > 12.138
    assert cert_24a1.phi_lower_bound > 0.138
    assert abs(cert_24a1.winding_number - 1.0) < 1e-6
    assert cert_24a1.deligne_tail_error_upper < cert_24a1.min_contour_magnitude
    assert cert_leech.phi_lower_bound > cert_24a1.phi_lower_bound


def test_certify_niemeier_zero_validation_errors() -> None:
    with pytest.raises(KeyError, match="Unknown Niemeier lattice"):
        certify_niemeier_zero_argument_principle("NotANiemeier", 12.15, 285.8)
    with pytest.raises(ValueError, match="radius"):
        certify_niemeier_zero_argument_principle("Leech", 12.15, 285.8, radius=0.0)
    with pytest.raises(ValueError, match="radius"):
        certify_niemeier_zero_argument_principle("Leech", 12.15, 285.8, radius=math.inf)
    with pytest.raises(ValueError, match="n_pts_per_side"):
        certify_niemeier_zero_argument_principle("Leech", 12.15, 285.8, n_pts_per_side=4)
    with pytest.raises(ValueError, match="n_tau_terms"):
        certify_niemeier_zero_argument_principle("Leech", 12.15, 285.8, n_tau_terms=10)
    with pytest.raises(ValueError, match="strictly inside Re\\(s\\) > 12"):
        certify_niemeier_zero_argument_principle(
            "Leech", 12.15121282, 285.79613, radius=0.5, n_pts_per_side=8, n_tau_terms=25
        )


def test_bohr_euler_phase_barrier_proves_strict_ordering() -> None:
    barrier = certify_bohr_euler_phase_barrier(prime_limit=5000)
    assert barrier.tier == "B"
    assert barrier.prime_sieve_limit == 5000
    assert barrier.applies_to_niemeier_count == 21
    assert 1.05 < barrier.sigma_pi_upper_bound < 1.15
    assert barrier.phi_upper_bound_for_nroots_ge_96 == pytest.approx(barrier.sigma_pi_upper_bound - 1.0)
    assert barrier.phi_upper_bound_for_nroots_ge_96 < 0.135

    with pytest.raises(ValueError, match="prime_limit"):
        certify_bohr_euler_phase_barrier(prime_limit=500)
    with pytest.raises(ValueError, match="prime_limit"):
        certify_bohr_euler_phase_barrier(prime_limit=True)


def test_theta_coefficients_classical_level_conway_sloane_exact() -> None:
    assert theta_coefficients_classical_level("D4", 6) == [1, 24, 24, 96, 24, 144, 96]
    assert theta_coefficients_classical_level("K12", 6) == [1, 0, 756, 4032, 20412, 60480, 139860]
    assert theta_coefficients_classical_level("BW16", 6) == [
        1,
        0,
        4320,
        61440,
        522720,
        2211840,
        8960640,
    ]

    with pytest.raises(ValueError, match="n_max"):
        theta_coefficients_classical_level("D4", 0)
    with pytest.raises(ValueError, match="n_max"):
        theta_coefficients_classical_level("D4", True)
    with pytest.raises(KeyError, match="Unsupported classical level lattice"):
        theta_coefficients_classical_level("E7", 6)


def test_audit_d4_k12_bw16_frustration_and_fricke_symmetry() -> None:
    report = audit_d4_k12_bw16_frustration(n_max=36)
    assert set(report.keys()) == {"D4", "K12", "BW16"}

    d4 = report["D4"]
    assert d4["dimension"] == 4
    assert d4["level"] == 2
    assert d4["dirichlet_invertible_unshifted"] is True
    assert d4["delta_euler_max_rel"] == 0.0
    assert d4["delta_mobius_max_rel"] == 0.0
    assert d4["is_exact_hecke_eigenform_up_to_n"] is True
    assert d4["fricke_auto_dual_evenness_error"] < 1e-40
    assert 2.0 < d4["kappa_auto_dual_indicative"] < 3.0

    k12 = report["K12"]
    assert k12["dimension"] == 12
    assert k12["level"] == 3
    assert k12["dirichlet_invertible_unshifted"] is False
    assert k12["delta_euler_max_rel"] > 0.9
    assert k12["delta_mobius_max_rel"] > 0.9
    assert k12["is_exact_hecke_eigenform_up_to_n"] is False
    assert k12["fricke_auto_dual_evenness_error"] < 1e-35
    assert 10.0 < k12["kappa_auto_dual_indicative"] < 15.0

    bw16 = report["BW16"]
    assert bw16["dimension"] == 16
    assert bw16["level"] == 2
    assert bw16["dirichlet_invertible_unshifted"] is False
    assert bw16["delta_euler_max_rel"] > 0.9
    assert bw16["delta_mobius_max_rel"] > 0.9
    assert bw16["is_exact_hecke_eigenform_up_to_n"] is False
    assert bw16["fricke_auto_dual_evenness_error"] < 1e-40
    assert 18.0 < bw16["kappa_auto_dual_indicative"] < 22.0

    with pytest.raises(ValueError, match="n_max"):
        audit_d4_k12_bw16_frustration(n_max=8)
    with pytest.raises(ValueError, match="n_max"):
        audit_d4_k12_bw16_frustration(n_max=False)


def test_sealed_receipt_integrity_and_public_repo_hygiene() -> None:
    assert RECEIPT_PATH.is_file(), f"Missing sealed receipt: {RECEIPT_PATH}"
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert data["schema"] == "hivemind.niemeier_zeta_and_d4_k12_bw16_receipt.v1"

    recorded_sha = data["receipt_sha256"]
    payload_without_sha = {k: v for k, v in data.items() if k != "receipt_sha256"}
    canonical = json.dumps(payload_without_sha, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == recorded_sha

    verdict = data["scalarization_kill_criterion_verdict"]
    assert verdict["strict_phi_ordering_proved"] is True
    assert verdict["phi_leech_lower"] > verdict["phi_24a1_lower"] > verdict["phi_nroots_ge_96_upper"]

    for rel_path in (
        "src/hivemind/compress/niemeier_zeta_certifier.py",
        "scripts/run_niemeier_zeta_and_d4_k12_bw16_audit.py",
        "artifacts/experiments/E_NIEMEIER_ZETA_AND_D4_K12_BW16_RECEIPT_2026-12-15.json",
    ):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert PRIVATE_TOKEN_RE.search(text) is None, f"Private token leaked in {rel_path}"
