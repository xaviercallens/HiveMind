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
    assert by_dom["lean4"]["target_pct"] == 95.0
    assert by_dom["lean4"]["status"] == "ACHIEVED_OWNER_APPROVED"
    assert by_dom["security"]["target_pct"] == 95.0
    assert by_dom["rust_verus"]["target_pct"] == 98.0
    assert by_dom["bio"]["target_pct"] == 95.0
    assert by_dom["bio"]["status"] == "ACHIEVED_OWNER_APPROVED"
    assert by_dom["phys"]["target_pct"] == 89.0
    assert by_dom["quantum"]["target_pct"] == 80.0
    assert v2_loop.DOMAIN_TARGETS["lean4"]["target_pct"] == 95.0
    assert v2_loop.DOMAIN_TARGETS["security"]["target_pct"] == 95.0
    assert v2_loop.DOMAIN_TARGETS["rust_verus"]["target_pct"] == 98.0
    assert v2_loop.DOMAIN_TARGETS["phys"]["target_pct"] == 89.0
    assert v2_loop.DOMAIN_TARGETS["quantum"]["target_pct"] == 80.0
    assert goals["hardware_governance"]["min_free_vram_mib"] == 4300
    assert goals["hardware_governance"]["gpu_budget_max_seconds"] == 9600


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


def test_v21_stabilizer_rollback_reset_and_wave2_prompts() -> None:
    import torch

    p = torch.nn.Parameter(torch.ones(4))
    opt = torch.optim.AdamW([p], lr=1.5e-5)
    (p.pow(2).sum()).backward()
    opt.step()
    assert len(opt.state) == 1
    new_lr = v2_loop.reset_optimizer_on_rollback(opt, lr_decay=0.5)
    assert len(opt.state) == 0
    assert abs(new_lr - 7.5e-6) < 1e-12

    assert "AddressSanitizer" in v2_loop._extract_diag({"error_trace": "ERROR: AddressSanitizer: stack-buffer-overflow"})

    pr_c = v2_loop.build_diagnostic_repair_prompt(
        "#include <string.h>\nvoid safe_copy(char *dst, size_t n, const char *src) {\n",
        "strcpy(dst, src);",
        "AddressSanitizer: stack-buffer-overflow",
        "security",
        language="c",
    )
    assert "```c" in pr_c and "// Diagnostic:" in pr_c

    pr_rs = v2_loop.build_diagnostic_repair_prompt(
        "fn clamp_u64(x: u64, lo: u64, hi: u64) -> (r: u64)\n    requires lo <= hi,",
        "{ x }",
        "postcondition not satisfied",
        "rust_verus",
    )
    assert "```rust" in pr_rs and "// Diagnostic:" in pr_rs

    pr_lean = v2_loop.build_diagnostic_repair_prompt(
        "theorem nat_add_rearrange (a b c : Nat) : (a + b) + c = (a + c) + b := by\n  ",
        "rfl",
        "tactic 'rfl' failed",
        "lean4",
    )
    assert "-- Diagnostic:" in pr_lean and ":= by" in pr_lean


def test_format_task_continuation_never_duplicates_signatures() -> None:
    sec_c = v2_loop.format_task_continuation(
        "// Fix CWE-125\n#include <stddef.h>\nint safe_get(const int *arr, size_t len, int idx, int fallback) {\n",
        "int safe_get(const int *arr, size_t len, int idx, int fallback) {\n    if (!arr) return fallback;\n    return arr[idx];\n}\n",
        "security",
        eos_token="<|endoftext|>",
    )
    assert not sec_c.lstrip().startswith("int safe_get")
    assert "if (!arr) return fallback;" in sec_c and sec_c.endswith("<|endoftext|>")

    sec_py = v2_loop.format_task_continuation(
        "# Fix CWE-502\nimport json\ndef parse_config(raw: str):\n",
        "import json\ndef parse_config(raw: str):\n    return json.loads(raw)\n",
        "security",
        eos_token="<|endoftext|>",
    )
    assert not sec_py.lstrip().startswith(("import ", "def "))
    assert "return json.loads(raw)" in sec_py

    q_py = v2_loop.format_task_continuation(
        "Write f.\n```python\ndef bell_phi_minus():\n",
        "def bell_phi_minus():\n    from qiskit import QuantumCircuit\n    return QuantumCircuit(2)\n",
        "quantum",
        eos_token="<|endoftext|>",
    )
    assert not q_py.lstrip().startswith("def ")
    assert q_py.endswith("```\n<|endoftext|>")

    rs_body = v2_loop.format_task_continuation(
        "fn foo(x: u64) -> (r: u64)\n```\n",
        "{\n    x + 1\n}",
        "rust_verus",
    )
    assert rs_body.strip().startswith("{") and rs_body.strip().endswith("}")


def test_query_t4_gpu_state_returns_well_formed_dict() -> None:
    st = v2_loop.query_t4_gpu_state()
    assert isinstance(st["free_mib"], int) and st["free_mib"] >= 0
    assert isinstance(st["external_pids"], list)

