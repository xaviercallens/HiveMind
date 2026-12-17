# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for the GWAYA x JEPA-X^2 fail-closed gate, tier planner, DPO pair builder & FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

import hivemind.jepa as jepa_pkg
from hivemind.jepa.gwaya_jepa_x2_bridge import (
    GWAYA_DPO_PAIR_SCHEMA,
    GWAYA_JEPA_X2_GATE_SCHEMA,
    GWAYA_JEPA_X2_MODELS_SCHEMA,
    GWAYA_JEPA_X2_PLAN_SCHEMA,
    GWAYA_MODEL_TIERS,
    build_gwaya_dpo_preference_pair,
    compute_laya_calibrated_score,
    evaluate_gwaya_stage0_gate,
    select_gwaya_jepa_x2_plan,
    summarize_gwaya_jepa_x2_models,
)
from hivemind.jepa.jepa_leanlm_server import create_jepa_leanlm_fastapi_app
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY


def test_gwaya_catalog_preserves_11_jepa_specialists_and_lazy_exports() -> None:
    assert len(JEPA_X_SPECIALIST_REGISTRY) == 11
    summary = summarize_gwaya_jepa_x2_models()
    assert summary["schema"] == GWAYA_JEPA_X2_MODELS_SCHEMA
    assert summary["tier_count"] == len(GWAYA_MODEL_TIERS) == 5
    assert "lean4" in summary["supported_languages"]
    assert jepa_pkg.summarize_gwaya_jepa_x2_models is summarize_gwaya_jepa_x2_models
    assert jepa_pkg.evaluate_gwaya_stage0_gate is evaluate_gwaya_stage0_gate


def test_gwaya_stage0_gate_fail_closed_across_languages() -> None:
    # Python: missing oracle -> UNVERIFIED_MISSING_ORACLE (fail-closed)
    py_ok = "def square(x: int) -> int:\n    return x * x\n"
    v_missing = evaluate_gwaya_stage0_gate(py_ok, "py", expected_signature="def square(x: int) -> int:", oracle_passed=None)
    assert v_missing.accepted is False
    assert v_missing.verdict == "UNVERIFIED_MISSING_ORACLE"
    assert v_missing.penalty_energy >= 1e6

    # Python: verified oracle + matching signature -> VERIFIED
    v_ok = evaluate_gwaya_stage0_gate(
        py_ok, "python", expected_signature="def square(x: int) -> int:", oracle_passed=True, energy_score=-1.5, confidence=0.9
    )
    assert v_ok.accepted is True
    assert v_ok.verdict == "VERIFIED"
    assert v_ok.calibrated_accept_prob > 0.9
    assert v_ok.penalty_energy < 0.1
    assert isinstance(v_ok.to_dict()["violations"], list)

    # Python: docstring-only function rejected
    v_doc = evaluate_gwaya_stage0_gate('def square(x: int) -> int:\n    "todo"\n', "python", oracle_passed=True)
    assert v_doc.accepted is False
    assert v_doc.verdict == "REJECTED_PLACEHOLDER"

    # Python: pass / empty rejected
    assert evaluate_gwaya_stage0_gate("def f(x):\n    pass\n", "python", oracle_passed=True).verdict == "REJECTED_PLACEHOLDER"
    assert evaluate_gwaya_stage0_gate("   ", "python", oracle_passed=True).verdict == "REJECTED_PLACEHOLDER"

    # Lean 4: sorry & custom inline axiom & statement drift
    lean_good = "theorem add_comm_nat (a b : Nat) : a + b = b + a := by\n  omega\n"
    assert evaluate_gwaya_stage0_gate(
        lean_good, "lean", expected_signature="theorem add_comm_nat (a b : Nat) : a + b = b + a", oracle_passed=True
    ).accepted is True
    assert evaluate_gwaya_stage0_gate(
        "theorem t : True := by\n  sorry\n", "lean4", oracle_passed=True
    ).verdict == "REJECTED_PLACEHOLDER"
    assert evaluate_gwaya_stage0_gate(
        "axiom cheat : False\ntheorem t : True := by\n  trivial\n", "lean4", oracle_passed=True
    ).verdict == "REJECTED_AXIOM"
    assert evaluate_gwaya_stage0_gate(
        "theorem other : True := by\n  trivial\n", "lean4", expected_signature="theorem target : 1 = 1", oracle_passed=True
    ).verdict == "REJECTED_STATEMENT_DRIFT"

    # Rust, C++, Go, unsupported, oracle failure, and raw snippet signature drift
    assert evaluate_gwaya_stage0_gate("pub fn f() { unimplemented!() }", "rs", oracle_passed=True).verdict == "REJECTED_PLACEHOLDER"
    assert evaluate_gwaya_stage0_gate(
        "pub fn double(x: i32) -> i32 { x * 2 }", "rust", expected_signature="fn double(x: i32) -> i32", oracle_passed=True
    ).accepted is True
    assert evaluate_gwaya_stage0_gate("int f() { return 1; }", "c++", expected_signature="int f()", oracle_passed=True).accepted is True
    assert evaluate_gwaya_stage0_gate("int g() { return 1; }", "cpp", expected_signature="int f()", oracle_passed=True).verdict == "REJECTED_STATEMENT_DRIFT"
    assert evaluate_gwaya_stage0_gate("func f() int { return 1 }", "golang", oracle_passed=False).verdict == "REJECTED_ORACLE"
    assert evaluate_gwaya_stage0_gate("x = 1", "fortran", oracle_passed=True).verdict == "UNVERIFIED_UNSUPPORTED_LANGUAGE"


def test_laya_calibrated_score_bounds_and_validation() -> None:
    p_hi = compute_laya_calibrated_score(is_ast_clean=True, oracle_passed=True, statement_locked=True, energy_score=-2.0, confidence=0.95)
    p_lo = compute_laya_calibrated_score(is_ast_clean=False, oracle_passed=False, statement_locked=False, energy_score=2.0, confidence=0.1)
    assert 0.0 <= p_lo < 0.1 < 0.9 < p_hi <= 1.0
    with pytest.raises(ValueError, match="energy_score"):
        compute_laya_calibrated_score(is_ast_clean=True, oracle_passed=True, statement_locked=True, energy_score=float("nan"))
    with pytest.raises(ValueError, match="confidence"):
        compute_laya_calibrated_score(is_ast_clean=True, oracle_passed=True, statement_locked=True, confidence=1.5)


def test_gwaya_vram_aware_planner_and_dpo_pair_builder() -> None:
    # Plenty of VRAM on T4 (11 GiB free - 4.3 GiB floor = 6.7 GiB usable) -> 7B for hard Lean prompt
    p_hard = select_gwaya_jepa_x2_plan("Prove Lean 4 theorem with omega Mathlib without sorry", vram_free_mib=11_000)
    assert p_hard.schema == GWAYA_JEPA_X2_PLAN_SCHEMA
    assert p_hard.selected_tier_id == "gwaya-lite-7b"
    assert p_hard.vram_headroom_after_load_mib >= 4300
    assert p_hard.avoid_blind_cascade is True

    # Exploratory Qwen3.5 9B selected only when opted in and headroom fits
    p_q35 = select_gwaya_jepa_x2_plan(
        "Prove Rust Verus vstd ensures requires", vram_free_mib=12_000, allow_exploratory_qwen35=True
    )
    assert p_q35.selected_tier_id == "gwenlaya-v4-9b"

    # Standard query -> E16 3B sweet spot
    p_std = select_gwaya_jepa_x2_plan("Write a helper to merge two sorted lists", vram_free_mib=9_000)
    assert p_std.selected_tier_id == "gwaya-lite-3b"

    # Tight VRAM -> clamped to 1.5B with warning rationale
    p_tight = select_gwaya_jepa_x2_plan("Prove Lean 4 theorem", vram_free_mib=5_000)
    assert p_tight.selected_tier_id == "gwaya-lite-1.5b"
    assert "Tight VRAM" in p_tight.rationale

    # Invalid args
    with pytest.raises(ValueError):
        select_gwaya_jepa_x2_plan("hi", vram_free_mib=-1)
    with pytest.raises(ValueError):
        select_gwaya_jepa_x2_plan("hi", max_repair_rounds=9)

    # DPO pair builder accepts real near-miss and rejects placeholders / duplicates / passing negatives
    pair = build_gwaya_dpo_preference_pair(
        prompt="Square x",
        accepted_code="def sq(x: int) -> int:\n    return x * x\n",
        rejected_code="def sq(x: int) -> int:\n    return x + x\n",
        language="python",
    )
    assert pair["schema"] == GWAYA_DPO_PAIR_SCHEMA
    assert pair["rejected_verdict"] == "REJECTED_ORACLE"
    assert len(pair["pair_sha256"]) == 64

    with pytest.raises(ValueError, match="placeholder"):
        build_gwaya_dpo_preference_pair("Square x", "def sq(x):\n    return x*x\n", "def sq(x):\n    pass\n", "python")
    with pytest.raises(ValueError, match="identical"):
        build_gwaya_dpo_preference_pair("Square x", "def sq(x):\n    return x*x\n", "def sq(x):\n    return x*x\n", "python")
    with pytest.raises(ValueError, match="passed"):
        build_gwaya_dpo_preference_pair(
            "Square x", "def sq(x):\n    return x*x\n", "def sq(x):\n    return x+x\n", "python", rejected_oracle_passed=True
        )
    with pytest.raises(ValueError, match="failed"):
        build_gwaya_dpo_preference_pair(
            "Square x", "def sq(x):\n    pass\n", "def sq(x):\n    return x+x\n", "python"
        )


def test_gwaya_jepa_x2_fastapi_endpoints() -> None:
    from hivemind.jepa.jepa_leanlm_server import IndexedLean4Theorem, JepaLeanLMEngine

    thm = IndexedLean4Theorem(
        item_id="t0",
        source="hivemind_spec",
        file_path="lean4/HiveMindSpec.lean",
        theorem_signature="theorem demo_true : True",
        proof_term=":= by trivial",
        identifiers=frozenset({"demo_true"}),
    )
    app = create_jepa_leanlm_fastapi_app(engine=JepaLeanLMEngine(indexed_theorems=[thm]))
    client = TestClient(app)

    r_models = client.get("/v2/jepa-x2/gwaya/models")
    assert r_models.status_code == 200
    assert r_models.json()["schema"] == GWAYA_JEPA_X2_MODELS_SCHEMA

    r_gate = client.post(
        "/v2/jepa-x2/gwaya/gate",
        json={"code": "def inc(x: int) -> int:\n    return x + 1\n", "language": "python", "oracle_passed": True},
    )
    assert r_gate.status_code == 200
    assert r_gate.json()["schema"] == GWAYA_JEPA_X2_GATE_SCHEMA
    assert r_gate.json()["accepted"] is True

    r_plan = client.post(
        "/v2/jepa-x2/gwaya/plan",
        json={"prompt": "Prove Lean 4 theorem with omega Mathlib without sorry", "vram_free_mib": 11000},
    )
    assert r_plan.status_code == 200
    assert r_plan.json()["selected_tier_id"] == "gwaya-lite-7b"
