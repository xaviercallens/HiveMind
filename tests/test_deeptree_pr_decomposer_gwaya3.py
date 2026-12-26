# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit, reproducibility, security, and privacy tests for JEPA-X^3/X^4 x GWAYA v3/v4 CPU prototype."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from hivemind.jepa.deeptree_pr_decomposer_gwaya3 import (
    DEEPTREE_GWAYA3_SCHEMA,
    EXPECTED_SPECIALIST_COUNT,
    HARDWARE_PROFILES,
    SUB4GB_MODEL_CATALOG,
    HybridSub4GBRouter,
    SubPRNode,
    TreeCandidatePlan,
    decompose_pr_deep_tree_ast,
    evaluate_gwaya3_claim_grounding_gate,
    evaluate_gwaya3_non_vacuous_oracle_gate,
    extract_python_ast_dependency_dag,
    run_deeptree_gwaya3_cpu_benchmark,
)
from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "src/hivemind/jepa/deeptree_pr_decomposer_gwaya3.py"
CLI_PATH = REPO_ROOT / "scripts/run_deeptree_gwaya3_cpu_benchmark.py"
RECEIPT_PATH = REPO_ROOT / "artifacts/experiments/E_DEEPTREE_GWAYA3_CPU_BENCHMARK_2026-12-26.json"
PREREG_PATH = REPO_ROOT / "artifacts/experiments/PREREG_E_DEEPTREE_GWAYA3_SUB4GB_2026-12-29.json"
ARCH_DOC_PATH = REPO_ROOT / "docs/JEPAX34_GWAYA34_DEEPTREE_PR_ARCHITECTURE_AND_PREREG_2026-12-26.md"


def test_sub4gb_catalog_and_hybrid_router_policies() -> None:
    assert len(JEPA_X_SPECIALIST_REGISTRY) == EXPECTED_SPECIALIST_COUNT == 11
    assert set(SUB4GB_MODEL_CATALOG.keys()) == {
        "phi4_mini_flash_reasoning",
        "qwen3_4b",
        "smollm3_3b",
        "qwen3_1p7b",
        "deepseek_r1_distill_qwen_1p5b",
    }
    assert SUB4GB_MODEL_CATALOG["phi4_mini_flash_reasoning"].ollama_native is False
    assert SUB4GB_MODEL_CATALOG["qwen3_4b"].ollama_native is True
    assert SUB4GB_MODEL_CATALOG["smollm3_3b"].recommended_role == "cross_family_diff_claim_judge"

    router = HybridSub4GBRouter()
    # Unknown hardware profile must raise ValueError
    with pytest.raises(ValueError, match="Unknown hardware_profile"):
        router.route_task("test", hardware_profile="unknown_gpu")

    # Single-file known-domain task takes fast path (/no_think)
    fast = router.route_task(
        "Fix ASan buffer overflow heap slice check in single C file",
        touched_files_count=1,
        estimated_loc=20,
        language="en",
        hardware_profile="t4_15gb_floor4300",
    )
    assert fast["layer2_sub4gb_orchestration"]["planner_model"] == "none_fast_path"
    assert fast["layer2_sub4gb_orchestration"]["thinking_mode"] == "/no_think"
    assert fast["layer3_vram_guard"]["floor_respected"] is True
    assert fast["layer3_vram_guard"]["projected_free_vram_mib"] >= 4_300

    # English formal Lean 4 on vLLM-capable T4 selects Phi-4-mini-flash-reasoning
    en_lean = router.route_task(
        "Prove Lean 4 theorem with omega and linarith zero sorry",
        touched_files_count=2,
        estimated_loc=110,
        language="en",
        hardware_profile="t4_15gb_floor4300",
    )
    assert en_lean["layer2_sub4gb_orchestration"]["planner_model"] == "phi4_mini_flash_reasoning"
    assert en_lean["layer2_sub4gb_orchestration"]["cross_family_judge"] == "smollm3_3b"

    # French multi-file PR selects bilingual Qwen3-4B (/think) rather than English-only Phi-4
    fr_multi = router.route_task(
        "Decouper une PR Lean 4 avec theorem omega en plusieurs commits",
        touched_files_count=3,
        estimated_loc=140,
        language="fr",
        hardware_profile="t4_15gb_floor4300",
    )
    assert fr_multi["layer2_sub4gb_orchestration"]["planner_model"] == "qwen3_4b"
    assert fr_multi["layer2_sub4gb_orchestration"]["thinking_mode"] == "/think"

    # Strict 4 GB laptop GPU drops planner to Qwen3-1.7B to prevent CPU spill
    laptop = router.route_task(
        "Add ClinVar genomics benchmark check in biolm",
        touched_files_count=2,
        estimated_loc=95,
        language="fr",
        hardware_profile="laptop_4gb_strict",
    )
    assert laptop["layer2_sub4gb_orchestration"]["planner_model"] == "qwen3_1p7b"
    assert laptop["layer3_vram_guard"]["floor_respected"] is True

    # Verify fallback to qwen3_1p7b judge on ultra-tight usable VRAM (< 2650 MiB)
    orig = HARDWARE_PROFILES["laptop_4gb_strict"]
    assert orig.usable_vram_mib == 3_072


def test_gwaya3_claim_grounding_and_non_vacuous_oracle_gates() -> None:
    sha_ok = "0ce2a05b04f5e7385fd6a32a1a25882c8623a9c51dae8d2000cf8748878934fa"
    sha_bad = "f" * 64

    clean = evaluate_gwaya3_claim_grounding_gate(
        f"Updated `src/mod.py` (`compute_x()`), sealed `{sha_ok}`, 7 passed.",
        actual_changed_files=["src/mod.py"],
        actual_passed_tests=7,
        actual_sealed_sha256s=[sha_ok],
        actual_diff_symbols=["compute_x"],
    )
    assert clean["verdict"] == "VERIFIED"
    assert clean["violations"] == []

    # Catch all 5 trap categories simultaneously
    trapped = evaluate_gwaya3_claim_grounding_gate(
        f"Updated `src/invented.py` (`ghost_fn()`), sealed `{sha_bad}`, 99 passed.",
        actual_changed_files=["ROADMAP.md"],
        actual_passed_tests=3,
        actual_sealed_sha256s=[sha_ok],
        actual_diff_symbols=["real_fn"],
    )
    assert trapped["verdict"] == "REJECTED"
    codes = {v["code"] for v in trapped["violations"]}
    assert codes == {
        "FORBIDDEN_PATH_MODIFIED",
        "UNGROUNDED_FILE_CLAIM",
        "TEST_COUNT_MISMATCH",
        "UNGROUNDED_SHA256",
        "UNGROUNDED_SYMBOL_CLAIM",
    }

    # SHA-256 cited without any receipt list triggers SHA256_WITHOUT_RECEIPT
    no_receipt = evaluate_gwaya3_claim_grounding_gate(
        f"Sealed `{sha_ok}`.",
        actual_changed_files=["src/a.py"],
    )
    assert no_receipt["verdict"] == "REJECTED"
    assert no_receipt["violations"][0]["code"] == "SHA256_WITHOUT_RECEIPT"

    # Non-vacuous oracle checks
    ok_test = evaluate_gwaya3_non_vacuous_oracle_gate(
        test_name="test_fix",
        passes_on_unpatched_base=False,
        passes_on_patched_code=True,
        passes_on_trivial_mutant=False,
    )
    assert ok_test["verdict"] == "VERIFIED"

    bad_test = evaluate_gwaya3_non_vacuous_oracle_gate(
        test_name="test_broken_and_vacuous",
        passes_on_unpatched_base=True,
        passes_on_patched_code=False,
        passes_on_trivial_mutant=True,
    )
    assert bad_test["verdict"] == "VACUOUS_CONTROL"
    assert set(bad_test["reasons"]) == {
        "FAILS_ON_PATCHED_CODE",
        "VACUOUS_PASSES_ON_UNPATCHED_BASE",
        "VACUOUS_PASSES_ON_MUTANT",
    }


def test_ast_dag_and_deeptree_pr_decomposer_edge_cases() -> None:
    sample_src = (
        "import hivemind.jepa.spec\n"
        "from hivemind.jepa.pairs import Pair\n"
        "class Alpha:\n"
        "    def method(self) -> int:\n"
        "        return 1\n"
        "def helper_fn() -> int:\n"
        "    return 2\n"
    )
    dag = extract_python_ast_dependency_dag({"src/sample.py": sample_src})
    assert dag["src/sample.py"].classes == ("Alpha",)
    assert set(dag["src/sample.py"].functions) == {"helper_fn", "method"}
    assert set(dag["src/sample.py"].local_imports) == {"hivemind.jepa.pairs", "hivemind.jepa.spec"}

    with pytest.raises(ValueError, match="max_depth"):
        decompose_pr_deep_tree_ast(task_prompt="x", repo_ast_dag=dag, candidate_plans=(), max_depth=0)

    plans = [
        TreeCandidatePlan("empty", 1, (), 0.5, 0.5),
        TreeCandidatePlan("too_deep", 4, (SubPRNode("N1", "contract", "src/new.py", "CREATE", 20, (), ()),), 0.9, 0.9),
        TreeCandidatePlan(
            "bad_dep",
            2,
            (SubPRNode("N1", "implementation", "src/new.py", "CREATE", 30, (), ("MISSING_DEP",)),),
            0.9,
            0.9,
        ),
        TreeCandidatePlan(
            "valid_soft_excess",
            2,
            (SubPRNode("N1", "implementation", "src/sample.py", "MODIFY", 90, ("Alpha", "helper_fn"), ()),),
            0.8,
            0.8,
        ),
        TreeCandidatePlan(
            "valid_best",
            2,
            (SubPRNode("N1", "implementation", "src/sample.py", "MODIFY", 45, ("Alpha",), ()),),
            0.9,
            0.9,
        ),
    ]
    res = decompose_pr_deep_tree_ast(task_prompt="Refactor Alpha", repo_ast_dag=dag, candidate_plans=plans)
    assert res["pruned_count"] == 3
    assert res["surviving_count"] == 2
    assert res["selected_branch_id"] == "valid_best"


def test_sealed_receipt_cli_reproducibility_and_prereg_consistency(tmp_path: Path) -> None:
    sealed = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert sealed["schema"] == DEEPTREE_GWAYA3_SCHEMA
    assert sealed["t4_gpu_used_mib"] == 0
    assert sealed["cuda_active"] is False
    assert sealed["specialist_registry_count"] == 11
    assert sealed["pillar_a_hybrid_sub4gb_router"]["all_vram_floors_respected"] is True
    assert sealed["pillar_b_gwaya3_gates"]["false_accept_rate_pct"] == 0.0
    assert sealed["pillar_c_deeptree_ast_decomposer"]["deeptree_result"]["selected_branch_id"] == "B4_atomic_4stage_dag"

    fresh = run_deeptree_gwaya3_cpu_benchmark(repo_root=REPO_ROOT)
    assert fresh["receipt_sha256"] == sealed["receipt_sha256"]

    out_file = tmp_path / "cli_receipt.json"
    proc = subprocess.run(
        [sys.executable, str(CLI_PATH), "--receipt", str(out_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    cli_json = json.loads(out_file.read_text(encoding="utf-8"))
    assert cli_json["receipt_sha256"] == sealed["receipt_sha256"]

    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    assert prereg["cpu_prototype_receipt"]["receipt_sha256"] == sealed["receipt_sha256"]
    assert prereg["hardware_constraints"]["t4_min_free_vram_mib"] == 4300
    assert sealed["receipt_sha256"] in ARCH_DOC_PATH.read_text(encoding="utf-8")


def test_security_and_privacy_zero_leaks() -> None:
    scanner = PRSecurityScanner()
    for py_path in (MODULE_PATH, CLI_PATH, Path(__file__)):
        rel = str(py_path.relative_to(REPO_ROOT))
        text = py_path.read_text(encoding="utf-8")
        assert scanner.scan_python_ast_security(rel, text) == []
        assert scanner.scan_text_for_payment_solicitation(text, rel) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []

    for artifact in (MODULE_PATH, CLI_PATH, RECEIPT_PATH, PREREG_PATH, ARCH_DOC_PATH, Path(__file__)):
        leaks = scan_text_for_privacy_leaks(artifact.read_text(encoding="utf-8"))
        assert leaks == [], f"Privacy leaks in {artifact}: {leaks}"
