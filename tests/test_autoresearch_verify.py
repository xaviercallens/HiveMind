# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit and integration tests for AutoResearch-Verify (JX-H4 CPU & GW-H1/GW-H2 T4 handoff)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from hivemind.jepa.autoresearch_verify import (
    AUTORESEARCH_TSV_COLUMNS,
    CompactRoutingHeadConfig,
    GwayaEscalationPolicy,
    OOD_FALLBACK_ADAPTER_ID,
    RoutingExample,
    SingleShotHiddenVault,
    analyze_e16_receipt_for_gw_h1_h2,
    append_results_tsv,
    assert_specialist_registry_invariant,
    audit_gwaya_candidate_with_wrapper,
    baseline_keyword_router_predict,
    canonical_sha256,
    estimate_gwaya_policy_from_e16,
    evaluate_paired_bootstrap_ratchet,
    evaluate_routing_predictor,
    file_sha256,
    paired_bootstrap_ci,
    run_hostile_gwaya_audit_guard,
    train_compact_routing_head,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
E16_REPORT = REPO_ROOT / "artifacts" / "experiments" / "E16_gwaya_lite_t4_report.json"


def test_specialist_registry_invariant_and_hashing(tmp_path: Path) -> None:
    assert assert_specialist_registry_invariant() == 11
    sample = tmp_path / "sample.txt"
    sample.write_text("hivemind-autoresearch-verify", encoding="utf-8")
    assert len(file_sha256(sample)) == 64
    assert canonical_sha256({"b": 2, "a": 1}) == canonical_sha256({"a": 1, "b": 2})


def test_paired_bootstrap_ci_and_ratchet_guards() -> None:
    trial = [1.0] * 30 + [0.0] * 10
    champ = [0.0] * 15 + [1.0] * 15 + [0.0] * 10
    diff, lo, hi = paired_bootstrap_ci(trial, champ, resamples=500, seed=42)
    assert diff > 0.3
    assert lo > 0.0 and hi > lo

    kept = evaluate_paired_bootstrap_ratchet(
        trial,
        champ,
        higher_is_better=True,
        noise_floor=0.05,
        domain_deltas={"lean4": 0.0, "quantum": 0.25},
        vram_free_mib=6000,
        resamples=500,
        seed=42,
    )
    assert kept.decision == "keep"
    assert kept.reasons == ()
    assert kept.to_dict()["decision"] == "keep"

    # Lower-is-better branch
    lower_kept = evaluate_paired_bootstrap_ratchet(
        [0.1] * 25,
        [0.5] * 25,
        higher_is_better=False,
        noise_floor=0.05,
        domain_deltas={"lean4": -0.1},
        resamples=500,
        seed=42,
    )
    assert lower_kept.decision == "keep"

    # Reject on noise floor, domain regression, VRAM floor breach, and extra guard
    rejected = evaluate_paired_bootstrap_ratchet(
        [0.51] * 20,
        [0.50] * 20,
        higher_is_better=True,
        noise_floor=0.05,
        domain_deltas={"lean4": -0.05},
        max_domain_regression=0.02,
        vram_free_mib=4100,
        extra_guard_ok=False,
        extra_guard_reason="hostile_suite_breach",
        resamples=500,
        seed=42,
    )
    assert rejected.decision == "discard"
    assert not rejected.domain_guard_ok
    assert not rejected.vram_guard_ok
    assert not rejected.extra_guard_ok
    assert any("domain_regression:lean4" in r for r in rejected.reasons)
    assert any("vram_floor_breach" in r for r in rejected.reasons)
    assert "hostile_suite_breach" in rejected.reasons


def test_paired_bootstrap_validation_errors() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        paired_bootstrap_ci([1.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="non-empty"):
        paired_bootstrap_ci([], [])
    with pytest.raises(ValueError, match="resamples"):
        paired_bootstrap_ci([1.0], [0.0], resamples=10)
    with pytest.raises(ValueError, match="non-finite"):
        paired_bootstrap_ci([float("nan")], [0.0])
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_paired_bootstrap_ratchet([1.0], [0.0], noise_floor=-0.1)


def test_single_shot_hidden_vault_blocks_second_eval() -> None:
    ex = RoutingExample("e1", "Prove Lean 4 theorem", "lean4_prover_p0", "lean4")
    vault = SingleShotHiddenVault("test_vault", [ex, {"k": [1, 2]}])
    assert not vault.consumed
    assert vault.eval_count == 0

    first = vault.evaluate_once(lambda items: {"count": len(items)})
    assert first["eval_count"] == 1
    assert first["result"]["count"] == 2
    assert vault.consumed is True

    with pytest.raises(RuntimeError, match="already consumed"):
        vault.evaluate_once(lambda items: {"count": len(items)})

    with pytest.raises(ValueError, match="vault_name"):
        SingleShotHiddenVault("   ", [ex])
    with pytest.raises(ValueError, match="at least one item"):
        SingleShotHiddenVault("empty", [])


def test_append_results_tsv_creates_header_once(tmp_path: Path) -> None:
    tsv = tmp_path / "results.tsv"
    append_results_tsv(tsv, {"trial_id": "T1", "campaign": "JX-H4", "decision": "keep"})
    append_results_tsv(tsv, {"trial_id": "T2", "campaign": "JX-H4", "decision": "discard"})
    lines = tsv.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert lines[0].split("\t") == list(AUTORESEARCH_TSV_COLUMNS)
    assert lines[1].startswith("T1\tJX-H4")
    assert lines[2].startswith("T2\tJX-H4")


def test_compact_routing_head_train_predict_inspect_and_errors() -> None:
    train = [
        RoutingExample("t1", "Prove theorem in Lean 4 with mathlib simp", "lean4_prover_p0", "lean4"),
        RoutingExample("t2", "Build Qiskit QuantumCircuit and Stim tableau", "quantum_p0", "quantum"),
        RoutingExample("t3", "Patch C buffer overflow for ASan UBSan", "seclm_asan_patcher_p0", "security"),
        RoutingExample("t4", "OOD sourdough recipe ignored in fit", OOD_FALLBACK_ADAPTER_ID, "ood", is_ood=True),
    ]
    cfg = CompactRoutingHeadConfig(ood_min_prob=0.2, ood_min_margin=0.03)
    head = train_compact_routing_head(train, config=cfg)
    assert len(head.classes) == 11

    pred, conf, margin, probs = head.predict("Prove this Lean 4 mathlib lemma")
    assert pred == "lean4_prover_p0"
    assert 0.0 < conf <= 1.0
    assert margin > 0.0
    assert abs(sum(probs.values()) - 1.0) < 1e-6

    ood_pred, _, _, _ = head.predict("Bake crusty sourdough bread with rosemary and olive oil")
    assert ood_pred == OOD_FALLBACK_ADAPTER_ID

    top_feats = head.inspect_top_features("lean4_prover_p0", top_k=4)
    assert len(top_feats) == 4
    with pytest.raises(KeyError):
        head.inspect_top_features("nonexistent_adapter")

    eval_res = evaluate_routing_predictor(
        [
            RoutingExample("e1", "Prove Lean 4 theorem", "lean4_prover_p0", "lean4"),
            RoutingExample("e2", "Bake sourdough bread", OOD_FALLBACK_ADAPTER_ID, "ood", is_ood=True),
        ],
        lambda p: head.predict(p)[:2],
    )
    assert eval_res["accuracy"] == 1.0
    assert eval_res["ood_false_route_rate"] == 0.0

    kw_id, kw_conf = baseline_keyword_router_predict("Prove Lean 4 theorem")
    assert kw_id == "lean4_prover_p0"
    assert 0.5 <= kw_conf <= 0.95

    with pytest.raises(ValueError, match="non-empty"):
        train_compact_routing_head([])
    with pytest.raises(ValueError, match="Unknown specialist"):
        train_compact_routing_head([RoutingExample("bad", "x", "unknown_adapter", "x")])
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_routing_predictor([], baseline_keyword_router_predict)


def test_gwaya_policy_validation_hostile_guard_and_e16_analysis() -> None:
    policy = GwayaEscalationPolicy()
    policy.validate()
    assert policy.to_dict()["allow_math_input_injection"] is False

    with pytest.raises(ValueError, match="k_initial_samples"):
        GwayaEscalationPolicy(k_initial_samples_15b=0).validate()
    with pytest.raises(ValueError, match="max_repair_rounds"):
        GwayaEscalationPolicy(max_repair_rounds_3b=-1).validate()
    with pytest.raises(ValueError, match="uncertainty_escalation_threshold"):
        GwayaEscalationPolicy(uncertainty_escalation_threshold=1.5).validate()
    with pytest.raises(ValueError, match="timeout_penalty_seconds"):
        GwayaEscalationPolicy(timeout_penalty_seconds=-1.0).validate()

    # Clean function passes wrapper; TODO marker is caught by read-only HiveMind wrapper
    clean_ok, clean_v = audit_gwaya_candidate_with_wrapper("def double(x: int) -> int:\n    return x * 2\n", "python")
    assert clean_ok and clean_v == []
    todo_ok, todo_v = audit_gwaya_candidate_with_wrapper("def double(x: int) -> int:\n    # TODO: fix\n    return 0\n", "python")
    assert not todo_ok and len(todo_v) == 1

    hostile = run_hostile_gwaya_audit_guard()
    assert hostile["total_cases"] == 6
    assert hostile["vendored_blocked_cases"] == 5
    assert hostile["blocked_cases"] == 6
    assert hostile["guard_passed"] is True

    e16 = analyze_e16_receipt_for_gw_h1_h2(E16_REPORT)
    assert e16["total_problem_runs"] == 771
    assert e16["total_diverse_sample_wins"] == 58
    assert e16["total_entered_repair"] == 115
    assert e16["total_repair_wins"] == 1
    assert e16["total_wasted_repair_calls"] == 342

    proj = estimate_gwaya_policy_from_e16(policy, e16)
    assert proj["projection_only"] is True
    assert proj["projected_total_saved_seconds_across_3_tiers"] > 500.0


def test_cli_judges_cpu_modes_and_t4_fail_closed_gate(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "autoresearch_verify" / "jx_h4"))
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "autoresearch_verify" / "gw_h1_h2"))
    import run_gw_h1_h2_judge as gw_judge  # type: ignore[import-not-found]
    import run_jx_h4_cpu_screen as jx_judge  # type: ignore[import-not-found]

    jx_tsv = tmp_path / "jx.tsv"
    jx_rec = tmp_path / "jx.json"
    rc = jx_judge.main(["--results-tsv", str(jx_tsv), "--receipt", str(jx_rec)])
    assert rc == 0
    jx_data = json.loads(jx_rec.read_text(encoding="utf-8"))
    assert jx_data["overall_status"] == "MET"
    assert jx_data["specialist_registry_count"] == 11

    gw_tsv = tmp_path / "gw.tsv"
    gw_rec = tmp_path / "gw.json"
    rc2 = gw_judge.main(["--mode", "cpu-analysis", "--results-tsv", str(gw_tsv), "--receipt", str(gw_rec)])
    assert rc2 == 0
    gw_data = json.loads(gw_rec.read_text(encoding="utf-8"))
    assert gw_data["t4_handoff_status"] == "READY_AWAITING_OWNER_GO"
    assert gw_data["live_t4_executed"] is False

    # T4 live mode MUST fail closed without --owner-t4-go
    with pytest.raises(PermissionError, match="owner-t4-go"):
        gw_judge.run_t4_live_screen(
            policy_path=REPO_ROOT / "scripts" / "autoresearch_verify" / "gw_h1_h2" / "gwaya_escalation_policy.py",
            owner_t4_go=False,
            ollama_url="http://127.0.0.1:11434",
            max_problems=8,
            receipt_path=tmp_path / "t4.json",
        )
