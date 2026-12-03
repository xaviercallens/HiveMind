#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for the JEPA-X v2 Compiler/Solver-Verified Autonomous Improvement Loop & Local Project Miner."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import jepa_x_v2_autonomous_improvement_loop as v2_loop  # noqa: E402
import mine_local_projects_jepa_x_corpus as miner  # noqa: E402


def test_target_goals_contract_matches_user_targets() -> None:
    goals = json.loads(v2_loop.GOALS_FILE.read_text(encoding="utf-8"))
    by_dom = {m["domain"]: m for m in goals["models"]}
    assert by_dom["lean4"]["target_pct"] == 99.0
    assert by_dom["security"]["target_pct"] == 95.0
    assert by_dom["rust_verus"]["target_pct"] == 99.0
    assert by_dom["bio"]["target_pct"] == 95.0
    assert by_dom["phys"]["target_pct"] == 90.0
    assert by_dom["quantum"]["target_pct"] == 90.0
    assert goals["hardware_governance"]["min_free_vram_mib"] == 4300


def test_diagnostic_repair_prompt_and_composite_score() -> None:
    pr = v2_loop.build_diagnostic_repair_prompt(
        "Write integrate_kepler.\n```python\ndef integrate_kepler(r0, v0, mu, t_end):\n",
        "    return (r0, v0)",
        "AssertionError: energy drift |dE/E0| = 2.4e-3 > 1e-6",
        "phys",
    )
    assert "DOP853" in pr and "Velocity-Verlet" in pr
    assert "def integrate_kepler" in pr
    assert "2.4e-3" in pr

    s_perfect = v2_loop.compute_v2_composite_score(
        oracle_passk_turn1=1.0, oracle_passk_turn2_repair=1.0, sym_r5=1.0, local_project_pass_rate=1.0
    )
    assert s_perfect == 100.0
    s_repair = v2_loop.compute_v2_composite_score(
        oracle_passk_turn1=0.5, oracle_passk_turn2_repair=1.0, sym_r5=0.95, local_project_pass_rate=1.0
    )
    assert 78.0 < s_repair < 82.0


def test_parametric_quantum_generator_and_privacy_filter() -> None:
    pairs = miner.generate_parametric_quantum_pairs(32)
    assert len(pairs) == 32
    for row in pairs:
        assert miner._is_clean(row["view_a"])
        assert miner._is_clean(row["view_b"])
    assert not miner._is_clean("this mentions " + "runux-ai" + "-runtime internally")


def test_organon_biosymbolicum_null_calibration_and_epistemic_tiers() -> None:
    mw = v2_loop.compute_mann_whitney_auroc_and_null_p([0.9, 1.0, 0.95, 0.88], [0.0, 0.1, 0.2, 0.05], n_perm=200)
    assert mw["auroc"] == 1.0
    assert mw["null_p_value"] < 0.05
    tier_b = v2_loop.assign_organon_epistemic_tier(
        promoted=True,
        zero_forget_ok=True,
        adversarial_faults_trapped=True,
        local_project_ok=True,
        opposite_findings_recorded=True,
    )
    assert tier_b.startswith("[B]")
    tier_c = v2_loop.assign_organon_epistemic_tier(
        promoted=False,
        zero_forget_ok=True,
        adversarial_faults_trapped=True,
        local_project_ok=True,
        opposite_findings_recorded=True,
    )
    assert tier_c.startswith("[C]")
