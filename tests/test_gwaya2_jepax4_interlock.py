# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit and integration tests for the GWAYA^2 x JEPA-X^4 interlocked architecture."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from hivemind.jepa.gwaya2_jepax4_interlock import (
    GWAYA2_VERSION,
    INTERLOCK_HYPOTHESIS_CATALOG,
    JEPA_X4_VERSION,
    ConvergenceGateInput,
    EpistemicGateStatus,
    assert_interlock_registry_invariant,
    build_gwaya2_jepax4_manifest,
    evaluate_gwaya2_candidate_gate,
    evaluate_jepax4_convergence_gate,
    plan_gwaya2_jepax4_interlock,
    verify_ortho_inj_ker_v0_leakage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_manifest_and_hypothesis_epistemic_honesty() -> None:
    assert assert_interlock_registry_invariant() == 11
    manifest = build_gwaya2_jepax4_manifest()
    assert manifest["gwaya2_version"] == GWAYA2_VERSION
    assert manifest["jepa_x4_version"] == JEPA_X4_VERSION
    assert manifest["specialist_registry_count"] == 11
    assert len(manifest["manifest_sha256"]) == 64
    assert len(INTERLOCK_HYPOTHESIS_CATALOG) == 10

    statuses = manifest["hypothesis_status_counts"]
    assert statuses[EpistemicGateStatus.VERIFIED_CPU.value] >= 2
    assert statuses[EpistemicGateStatus.VERIFIED_LEAN4.value] >= 1
    assert statuses[EpistemicGateStatus.PREREGISTERED_PENDING_GPU.value] >= 3
    assert statuses[EpistemicGateStatus.DEFERRED_UNVERIFIED.value] >= 4


def test_convergence_gate_fail_closed_and_unlock_conditions() -> None:
    default_dec = evaluate_jepax4_convergence_gate(ConvergenceGateInput())
    assert default_dec.interlock_mode == "STAGE0_SAFE_INTERLOCK"
    assert not default_dec.full_convergence_unlocked
    assert len(default_dec.blocking_gates) == 3

    # Fail on every individual guard condition
    all_bad = evaluate_jepax4_convergence_gate(
        ConvergenceGateInput(
            e17_good_views_status="NOT_MET",
            e7b_looped_kv_status="NOT_MET",
            gw_h1_h2_t4_status="NOT_MET",
            jx_h4_cpu_status="NOT_MET",
            hostile_ast_block_rate=0.83,
            vram_free_mib=4000,
        )
    )
    assert not all_bad.full_convergence_unlocked
    assert len(all_bad.blocking_gates) == 6
    assert any("vram_free_mib=4000" in b for b in all_bad.blocking_gates)
    assert any("hostile_ast_block_rate" in b for b in all_bad.blocking_gates)

    # Full unlock only when every prerequisite receipt is MET + VRAM & hostile guard pass
    unlocked = evaluate_jepax4_convergence_gate(
        ConvergenceGateInput(
            e17_good_views_status="MET",
            e7b_looped_kv_status="MET",
            gw_h1_h2_t4_status="MET",
            jx_h4_cpu_status="MET",
            hostile_ast_block_rate=1.0,
            vram_free_mib=9000,
        )
    )
    assert unlocked.interlock_mode == "STAGE1_FULL_CONVERGENCE"
    assert unlocked.full_convergence_unlocked is True
    assert unlocked.blocking_gates == ()
    assert "jepax4_looped_backbone_terminal_kv_sharing" in unlocked.active_capabilities
    assert "distilled_prefill_student_deferred" in unlocked.locked_capabilities


def test_ortho_inj_ker_v0_leakage_theorem172_and_validation() -> None:
    v0 = [1.0, 0.0, 0.0, 0.0]
    h_ker = [0.0, 2.0, -1.0, 3.0]
    e_ker = [0.0, 1.0, 4.0, -2.0]
    res_ker = verify_ortho_inj_ker_v0_leakage(h_ker, e_ker, v0)
    assert res_ker["ortho_inj_exact"] is True
    assert res_ker["thm172_identity_holds"] is True
    assert res_ker["inputs_in_ker_v0"] is True
    assert res_ker["ker_v0_preserved"] is True

    e_non_ker = [2.0, 1.0, 0.5, -1.0]
    res_leak = verify_ortho_inj_ker_v0_leakage(h_ker, e_non_ker, v0)
    assert res_leak["ortho_inj_exact"] is True
    assert res_leak["thm172_identity_holds"] is True
    assert res_leak["inputs_in_ker_v0"] is False
    assert abs(res_leak["dot_carry_v0"] - res_leak["expected_leakage_thm172"]) < 1e-9

    with pytest.raises(ValueError, match="equal length"):
        verify_ortho_inj_ker_v0_leakage([1.0, 2.0], [1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="non-empty"):
        verify_ortho_inj_ker_v0_leakage([], [], [])
    with pytest.raises(ValueError, match="finite"):
        verify_ortho_inj_ker_v0_leakage([float("nan")], [1.0], [1.0])


def test_plan_gwaya2_jepax4_domain_injection_guard_and_tiers() -> None:
    # 1.5b edge tier: k=4 diverse samples, 0 repair rounds
    edge_plan = plan_gwaya2_jepax4_interlock(
        "Patch this C buffer overflow for ASan.",
        vram_free_mib=7_000,
        prefer_edge_15b=True,
    )
    assert edge_plan.selected_tier_id == "gwaya-lite-1.5b"
    assert edge_plan.k_initial_diverse_samples == 4
    assert edge_plan.max_repair_rounds == 0
    assert edge_plan.escalation_ladder_order == ("gwaya-lite-1.5b", "gwaya-lite-3b", "gwaya-lite-7b")
    assert edge_plan.enable_prelude_ortho_inj is False
    assert edge_plan.to_dict()["schema"] == "hivemind.gwaya2_jepax4_interlock.v1"

    # 3b sweet spot tier (general coding prompt with enough VRAM): k=3, 1 repair round
    mid_plan = plan_gwaya2_jepax4_interlock(
        "Write a Python helper to sort dictionary items cleanly.",
        vram_free_mib=10_500,
    )
    assert mid_plan.selected_tier_id == "gwaya-lite-3b"
    assert mid_plan.k_initial_diverse_samples == 3
    assert mid_plan.max_repair_rounds == 1

    # 7b specialist tier with Stage-1 unlocked: math/lean4 keeps OrthoInj OFF, security turns it ON
    unlocked_in = ConvergenceGateInput(
        e17_good_views_status="MET",
        e7b_looped_kv_status="MET",
        gw_h1_h2_t4_status="MET",
        jx_h4_cpu_status="MET",
        hostile_ast_block_rate=1.0,
        vram_free_mib=12_000,
    )
    lean_plan = plan_gwaya2_jepax4_interlock(
        "Prove this Lean 4 mathlib lemma with omega.",
        vram_free_mib=12_000,
        gate_input=unlocked_in,
    )
    assert lean_plan.selected_tier_id == "gwaya-lite-7b"
    assert lean_plan.k_initial_diverse_samples == 2
    assert lean_plan.max_repair_rounds == 0
    assert lean_plan.enable_prelude_ortho_inj is False
    assert lean_plan.use_looped_terminal_kv is True

    sec_plan = plan_gwaya2_jepax4_interlock(
        "Patch this C buffer overflow for ASan and UBSan.",
        vram_free_mib=12_000,
        gate_input=unlocked_in,
    )
    assert sec_plan.enable_prelude_ortho_inj is True
    assert sec_plan.use_good_view_latent_critic is True


def test_gwaya2_candidate_gate_and_cpu_audit_cli(tmp_path: Path) -> None:
    clean = evaluate_gwaya2_candidate_gate(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        "python",
        oracle_passed=True,
    )
    assert clean["accepted"] is True
    assert clean["wrapper_clean"] is True

    todo = evaluate_gwaya2_candidate_gate(
        "def add(a: int, b: int) -> int:\n    # TODO: implement\n    return 0\n",
        "python",
        oracle_passed=True,
    )
    assert todo["accepted"] is False
    assert todo["wrapper_clean"] is False
    assert todo["verdict"] == "REJECTED_WRAPPER_COMMENT_MARKER"

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import audit_gwaya2_jepax4_interlock as audit_cli  # type: ignore[import-not-found]

    rec_path = tmp_path / "interlock_audit.json"
    rc = audit_cli.main(["--receipt", str(rec_path)])
    assert rc == 0
    data = json.loads(rec_path.read_text(encoding="utf-8"))
    assert data["all_cpu_invariants_passed"] is True
    assert data["interlock_mode_current"] == "STAGE0_SAFE_INTERLOCK"
