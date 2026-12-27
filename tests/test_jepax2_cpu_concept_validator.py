# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit, reproducibility, security, and privacy tests for JEPA-X^2 CPU concept validation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY
from hivemind.jepa.jepax2_cpu_concept_validator import (
    CONCEPT_VALIDATOR_SCHEMA,
    EXPECTED_SPECIALIST_COUNT,
    compute_concept_validation_receipt_sha256,
    compute_dead_dims_pct,
    compute_deterministic_vicreg_loss,
    compute_rankme_effective_rank,
    compute_sadl_supply_demand_loss,
    run_all_jepax2_cpu_concept_validations,
    run_v1_sadl_vs_sigreg_cpu,
    run_v2_jepa_dna_2stage_freeze_and_ker_v0_cpu,
    run_v3_sgdm_vs_adamw_ema_cpu,
    run_v4_intact_guarded_cbf_reachy_cpu,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = REPO_ROOT / "artifacts/experiments/E_JEPAX2_CPU_CONCEPT_VALIDATION_2026-12-26.json"
REVIEW_DOC_PATH = REPO_ROOT / "docs/JUNIOR_LOOP1_WSP0_V2_REVIEW_AND_JEPAX2_PLAN_2026-12-26.md"
ROADMAP_PATH = REPO_ROOT / "docs/roadmap/JEPA_X_MULTI_DOMAIN_ROADMAP_2026.md"
VALIDATOR_SRC_PATH = REPO_ROOT / "src/hivemind/jepa/jepax2_cpu_concept_validator.py"
CLI_SCRIPT_PATH = REPO_ROOT / "scripts/run_jepax2_cpu_concept_validation.py"


def test_rankme_effective_rank_and_edge_cases() -> None:
    torch.manual_seed(0)
    full_rank = torch.randn(64, 16)
    rank_full = compute_rankme_effective_rank(full_rank)
    assert 10.0 < rank_full <= 16.0

    # Rank-1 matrix collapses to effective rank ~1.0
    col = torch.linspace(-2.0, 2.0, 32).unsqueeze(1)
    rank_one = col @ torch.ones((1, 8))
    assert compute_rankme_effective_rank(rank_one) == pytest.approx(1.0, abs=1e-4)

    # Constant / zero tensor safely returns 1.0
    zeros = torch.zeros((16, 8))
    assert compute_rankme_effective_rank(zeros) == 1.0

    # Invalid shapes raise ValueError
    with pytest.raises(ValueError):
        compute_rankme_effective_rank(torch.ones((1, 8)))
    with pytest.raises(ValueError):
        compute_rankme_effective_rank(torch.ones(8))


def test_dead_dims_and_sadl_and_vicreg_losses() -> None:
    # Half alive, half collapsed
    x = torch.zeros((32, 8))
    torch.manual_seed(1)
    x[:, :4] = torch.randn(32, 4)
    assert compute_dead_dims_pct(x) == 50.0

    # SADL triggers positive penalty when encoder H has huge shared mean bias vs centered projector Z
    h_biased = torch.full((32, 16), 10.0) + 0.01 * torch.randn(32, 16)
    z_spread = torch.randn(32, 16)
    loss_biased, q_val, k_val = compute_sadl_supply_demand_loss(h_biased, z_spread)
    assert float(loss_biased.item()) > 0.0
    assert q_val > k_val

    # SADL produces zero loss when supply >= demand (low-variance projector, high-variance encoder)
    h_rich = torch.randn(32, 16)
    z_tiny = 0.001 * h_rich
    loss_rich, q_rich, k_rich = compute_sadl_supply_demand_loss(h_rich, z_tiny)
    assert float(loss_rich.item()) == 0.0
    assert k_rich >= q_rich

    # Deterministic VICReg returns finite positive loss and penalizes collapse
    z_collapsed = 0.01 * torch.randn(32, 16)
    z_iso = torch.randn(64, 16)
    v_col = float(compute_deterministic_vicreg_loss(z_collapsed).item())
    v_iso = float(compute_deterministic_vicreg_loss(z_iso).item())
    assert v_col > v_iso > 0.0


def test_individual_v1_v2_v3_v4_cpu_experiments() -> None:
    v1 = run_v1_sadl_vs_sigreg_cpu(seeds=(3072,), steps=10, batch_size=16)
    assert v1["experiment"] == "V1_SADL_VS_POSTNORM_COLLAPSE"
    for regime in ("nominal_lr_1e3", "stress_lr_4e3"):
        arms = v1["regimes"][regime]
        assert set(arms.keys()) == {
            "post_norm_sigreg_only",
            "pre_norm_sigreg_only",
            "pre_norm_sigreg_plus_sadl",
        }
        assert arms["pre_norm_sigreg_plus_sadl"]["mean_encoder_supply_k"] > arms["post_norm_sigreg_only"]["mean_encoder_supply_k"]

    v2 = run_v2_jepa_dna_2stage_freeze_and_ker_v0_cpu(seeds=(3072,), total_steps=20, freeze_steps=8)
    assert v2["arms"]["two_stage_freeze_predictor_warmup"]["mean_early_encoder_drift"] == 0.0
    assert v2["arms"]["two_stage_freeze_predictor_warmup"]["max_p0_annihilation_norm"] < 1e-6
    assert v2["arms"]["two_stage_freeze_predictor_warmup"]["mean_rankme_h"] > 20.0

    v3 = run_v3_sgdm_vs_adamw_ema_cpu(seeds=(3072,), steps=20)
    assert set(v3["arms"].keys()) == {"sgdm_momentum_0p9", "adamw_default"}
    assert v3["arms"]["sgdm_momentum_0p9"]["mean_ema_rankme"] > 10.0

    v4 = run_v4_intact_guarded_cbf_reachy_cpu(seed=3072)
    assert v4["modes"]["intact_guarded_a_cbf"]["safe_episodes"] == "12/12"
    assert v4["modes"]["intact_guarded_a_cbf"]["safe_rate_pct"] == 100.0
    assert v4["modes"]["intact_guarded_a_cbf"]["min_observed_cbf_margin"] >= 0.0
    assert v4["modes"]["intact_direct_unshielded"]["safe_rate_pct"] < 100.0


def test_sealed_receipt_matches_deterministic_reexecution_and_cli(tmp_path: Path) -> None:
    assert len(JEPA_X_SPECIALIST_REGISTRY) == EXPECTED_SPECIALIST_COUNT == 11
    assert RECEIPT_PATH.exists(), f"Missing sealed receipt: {RECEIPT_PATH}"
    sealed = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))

    assert sealed["schema"] == CONCEPT_VALIDATOR_SCHEMA
    assert sealed["t4_gpu_used_mib"] == 0
    assert sealed["cuda_active"] is False
    assert sealed["specialist_registry_count"] == 11

    # 1. Verify internal SHA-256 tamper integrity via production sealer (single source of truth)
    assert sealed["receipt_sha256"] == compute_concept_validation_receipt_sha256(sealed)

    # 2. Re-run full suite via Python API and CLI subprocess; verify bit-exact determinism on same CPU
    fresh = run_all_jepax2_cpu_concept_validations()
    out_file = tmp_path / "cli_receipt.json"
    proc = subprocess.run(
        [sys.executable, str(CLI_SCRIPT_PATH), "--receipt", str(out_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    cli_data = json.loads(out_file.read_text(encoding="utf-8"))
    assert cli_data["receipt_sha256"] == fresh["receipt_sha256"]
    assert "recorded_at_utc" in cli_data

    # 3. Verify cross-CPU BLAS scientific parity on EVERY numeric field with per-field scaled tolerances
    _assert_receipt_numeric_parity(fresh, sealed)

    # Verify the parity check accepts CI's exact float32 round-off
    ci_variant = json.loads(json.dumps(sealed))
    ci_variant["v2_jepa_dna_2stage_freeze_ker_v0"]["arms"]["joint_from_step0"]["max_p0_annihilation_norm"] = 1.903e-10
    ci_variant["v2_jepa_dna_2stage_freeze_ker_v0"]["arms"]["two_stage_freeze_predictor_warmup"][
        "max_p0_annihilation_norm"
    ] = 9.511e-11
    _assert_receipt_numeric_parity(ci_variant, sealed)

    # Verify the parity check REJECTS meaningful perturbations on every pillar (including all 6 review cases)
    def _clone() -> dict:
        return json.loads(json.dumps(sealed))

    bad_cases = []
    # V1 RankMe drift
    c = _clone()
    c["v1_sadl_vs_sigreg"]["regimes"]["nominal_lr_1e3"]["post_norm_sigreg_only"]["mean_rankme_h"] += 0.1
    bad_cases.append(("v1_rankme", c))
    # V1 mean_encoder_supply_k zeroed out
    c = _clone()
    for reg in c["v1_sadl_vs_sigreg"]["regimes"].values():
        for arm in reg.values():
            arm["mean_encoder_supply_k"] = 0.0
    bad_cases.append(("v1_supply_k_zero", c))
    # V1 pre_norm_sigreg_plus_sadl k inflated 3.4x (0.0074 -> 0.0254)
    c = _clone()
    c["v1_sadl_vs_sigreg"]["regimes"]["nominal_lr_1e3"]["pre_norm_sigreg_plus_sadl"]["mean_encoder_supply_k"] = 0.0254
    bad_cases.append(("v1_supply_k_3p4x", c))
    # V1 dead dims inflated (0.0 -> 1.9%)
    c = _clone()
    c["v1_sadl_vs_sigreg"]["regimes"]["nominal_lr_1e3"]["pre_norm_sigreg_plus_sadl"]["mean_dead_dims_h_pct"] = 1.9
    bad_cases.append(("v1_dead_dims", c))
    # V2 P0 leak (9.9e-7 > 1e-8)
    c = _clone()
    c["v2_jepa_dna_2stage_freeze_ker_v0"]["arms"]["joint_from_step0"]["max_p0_annihilation_norm"] = 9.9e-7
    bad_cases.append(("v2_p0_leak", c))
    # V2 frozen arm early drift non-zero (0.0 -> 9e-6)
    c = _clone()
    c["v2_jepa_dna_2stage_freeze_ker_v0"]["arms"]["two_stage_freeze_predictor_warmup"][
        "mean_early_encoder_drift"
    ] = 9e-6
    bad_cases.append(("v2_frozen_drift", c))
    # V3 std_val_ema_cosine zeroed out
    c = _clone()
    for arm in c["v3_sgdm_vs_adamw_ema"]["arms"].values():
        arm["std_val_ema_cosine"] = 0.0
    bad_cases.append(("v3_std_zero", c))
    # V4 CBF margin shifted
    c = _clone()
    c["v4_intact_guarded_cbf_reachy"]["modes"]["intact_guarded_a_cbf"]["min_observed_cbf_margin"] -= 0.02
    bad_cases.append(("v4_cbf_margin", c))

    for label, bad_receipt in bad_cases:
        with pytest.raises(AssertionError, match="."):
            _assert_receipt_numeric_parity(bad_receipt, sealed)


_V1_FIELD_TOLERANCES: dict[str, dict[str, float]] = {
    "mean_encoder_supply_k": {"rel": 5e-2, "abs": 1e-5},
    "mean_dead_dims_h_pct": {"abs": 1e-3},
    "std_rankme_h": {"rel": 5e-2, "abs": 1e-4},
    "mean_rankme_h": {"abs": 5e-2},
    "mean_rankme_z": {"abs": 5e-2},
}

_V3_FIELD_TOLERANCES: dict[str, dict[str, float]] = {
    "mean_ema_rankme": {"abs": 5e-2},
    "mean_val_ema_cosine": {"abs": 5e-3},
    "std_val_ema_cosine": {"rel": 5e-2, "abs": 1e-4},
}


def _assert_receipt_numeric_parity(actual: dict, expected: dict) -> None:
    """Compare every numeric metric across V1-V4 with per-field scaled cross-CPU tolerances."""
    for reg, arms in expected["v1_sadl_vs_sigreg"]["regimes"].items():
        for arm, metrics in arms.items():
            act_m = actual["v1_sadl_vs_sigreg"]["regimes"][reg][arm]
            assert set(metrics.keys()) == set(_V1_FIELD_TOLERANCES.keys())
            for k, val in metrics.items():
                tol = _V1_FIELD_TOLERANCES[k]
                assert act_m[k] == pytest.approx(val, **tol), f"V1 {reg}/{arm}/{k}: {act_m[k]} != {val}"
    for arm, metrics in expected["v2_jepa_dna_2stage_freeze_ker_v0"]["arms"].items():
        act_m = actual["v2_jepa_dna_2stage_freeze_ker_v0"]["arms"][arm]
        assert act_m["max_p0_annihilation_norm"] < 1e-8, f"V2 {arm} P0 leak: {act_m['max_p0_annihilation_norm']}"
        exp_drift = metrics["mean_early_encoder_drift"]
        if exp_drift == 0.0:
            assert act_m["mean_early_encoder_drift"] == 0.0, f"V2 {arm} frozen drift != 0.0"
        else:
            assert act_m["mean_early_encoder_drift"] == pytest.approx(exp_drift, rel=5e-2, abs=1e-6)
        assert act_m["mean_final_ema_cosine"] == pytest.approx(metrics["mean_final_ema_cosine"], abs=5e-3)
        assert act_m["std_final_ema_cosine"] == pytest.approx(metrics["std_final_ema_cosine"], rel=5e-2, abs=1e-4)
        assert act_m["mean_rankme_h"] == pytest.approx(metrics["mean_rankme_h"], abs=5e-2)
    for arm, metrics in expected["v3_sgdm_vs_adamw_ema"]["arms"].items():
        act_m = actual["v3_sgdm_vs_adamw_ema"]["arms"][arm]
        assert set(metrics.keys()) == set(_V3_FIELD_TOLERANCES.keys())
        for k, val in metrics.items():
            tol = _V3_FIELD_TOLERANCES[k]
            assert act_m[k] == pytest.approx(val, **tol), f"V3 {arm}/{k}: {act_m[k]} != {val}"
    for mode, metrics in expected["v4_intact_guarded_cbf_reachy"]["modes"].items():
        act_m = actual["v4_intact_guarded_cbf_reachy"]["modes"][mode]
        assert act_m["safe_episodes"] == metrics["safe_episodes"]
        assert act_m["safe_rate_pct"] == metrics["safe_rate_pct"]
        assert act_m["min_observed_cbf_margin"] == pytest.approx(metrics["min_observed_cbf_margin"], abs=5e-3)
        assert act_m["mean_gaze_error_deg"] == pytest.approx(metrics["mean_gaze_error_deg"], abs=0.1)


def test_security_privacy_and_doc_consistency() -> None:
    # 1. Verify PRSecurityScanner 4-layer static security checks pass on all new Python files
    scanner = PRSecurityScanner()
    for py_path in (VALIDATOR_SRC_PATH, CLI_SCRIPT_PATH, Path(__file__)):
        rel = str(py_path.relative_to(REPO_ROOT))
        text = py_path.read_text(encoding="utf-8")
        assert scanner.scan_python_ast_security(rel, text) == []
        assert scanner.scan_text_for_payment_solicitation(text, rel) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []

    # 2. Verify zero privacy leaks on all newly created files and the newly appended Section 10 slice
    for new_path in (VALIDATOR_SRC_PATH, CLI_SCRIPT_PATH, RECEIPT_PATH, REVIEW_DOC_PATH):
        leaks = scan_text_for_privacy_leaks(new_path.read_text(encoding="utf-8"))
        assert leaks == [], f"Privacy leaks in {new_path}: {leaks}"

    roadmap_text = ROADMAP_PATH.read_text(encoding="utf-8")
    sec10_idx = roadmap_text.index("## 10. Loop 1 / `v0.9.0` / `WSP-0` Integration")
    sec10_slice = roadmap_text[sec10_idx:]
    assert scan_text_for_privacy_leaks(sec10_slice) == []

    # 3. Verify sealed SHA-256 is cited accurately in both review doc and roadmap Section 10
    sealed_sha = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))["receipt_sha256"]
    assert sealed_sha in REVIEW_DOC_PATH.read_text(encoding="utf-8")
    assert sealed_sha in sec10_slice
    assert "UNVERIFIED_DEMO" in REVIEW_DOC_PATH.read_text(encoding="utf-8")
    assert "UNVERIFIED_DEMO" in sec10_slice
