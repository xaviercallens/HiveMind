# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the JEPA-X^2 6-stage continuous GPU-training / CPU-inference pipeline & Python CPU oracle."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import sys

import pytest

from hivemind.jepa.jepa_x2_continuous_pipeline import (
    CANONICAL_STAGE_ORDER,
    JEPA_X2_CONTINUOUS_SCHEMA,
    JEPA_X2_STAGE_SPECS,
    StageRunMetrics,
    audit_pipeline_finops_budget,
    audit_stage_readiness,
    build_continuous_campaign_plan_receipt,
    build_stage_commands,
    evaluate_stage_promotion_gate,
    resolve_ordered_stages,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import python_jepa_x2_oracle_verifier as py_oracle  # noqa: E402

RECEIPT_PATH = (
    REPO_ROOT
    / "artifacts"
    / "experiments"
    / "JEPA_X2_CONTINUOUS_CAMPAIGN_PLAN_RECEIPT_2026-12-16.json"
)
WORKFLOW_PATH = REPO_ROOT / "workflows" / "jepa_x2_gpu_train_cpu_infer_workflow.json"
ROADMAP_X2_PATH = REPO_ROOT / "docs" / "roadmap" / "JEPA_X2_CONTINUOUS_LOOP_ROADMAP_2026_2027.md"
ROADMAP_PARENT_PATH = REPO_ROOT / "docs" / "roadmap" / "JEPA_X_MULTI_DOMAIN_ROADMAP_2026.md"

PRIVATE_TOKEN_RE = re.compile(
    r"\b(?:veridial|sundial|optimal_energy|optimalenergyai|optimal_universality|"
    r"socrateai-numerica|numerica_repo|runux-ai-runtime)\b",
    re.IGNORECASE,
)


def test_canonical_6stage_order_and_warmstart_checkpoints() -> None:
    assert CANONICAL_STAGE_ORDER == ("lean4", "python", "rust_verus", "bio", "phys", "quantum")
    all_specs = resolve_ordered_stages()
    assert [s.domain_key for s in all_specs] == list(CANONICAL_STAGE_ORDER)
    assert [s.stage_index for s in all_specs] == [1, 2, 3, 4, 5, 6]

    # Out-of-order subset with duplicates is normalized to canonical order
    sub = resolve_ordered_stages(["quantum", "lean4", "python", "lean4"])
    assert [s.domain_key for s in sub] == ["lean4", "python", "quantum"]

    # Every stage warm-starts from an existing campaign checkpoint under callensxavier/*
    for spec in all_specs:
        assert spec.hf_repo_id.startswith("callensxavier/")
        assert spec.warmstart_ckpt_7b.endswith(".pt")
        assert spec.warmstart_ckpt_15b.endswith(".pt")
        assert spec.min_eval_seeds >= 5
        assert spec.min_validation_tasks >= 12
        assert (REPO_ROOT / spec.cpu_oracle_script).is_file(), f"Missing oracle {spec.cpu_oracle_script}"
        assert (REPO_ROOT / spec.training_driver_script).is_file(), f"Missing driver {spec.training_driver_script}"

    with pytest.raises(ValueError, match="must not be empty"):
        resolve_ordered_stages([])
    with pytest.raises(KeyError, match="Unknown JEPA-X\\^2 stage"):
        resolve_ordered_stages(["unknown_domain"])


def test_finops_budget_governance_and_negative_controls() -> None:
    t4 = audit_pipeline_finops_budget(gpu_profile="t4")
    assert t4.compliant is True
    assert t4.provisioning_model == "SPOT"
    assert t4.total_max_gpu_hours == 14
    assert t4.est_total_campaign_usd < 3.0
    assert t4.cpu_inference_gpu_vram_mib == 0

    l4 = audit_pipeline_finops_budget(gpu_profile="l4")
    assert l4.compliant is True
    assert l4.est_total_campaign_usd < 5.0

    rtx = audit_pipeline_finops_budget(gpu_profile="local_rtx2070")
    assert rtx.compliant is True
    assert rtx.est_total_campaign_usd == 0.0

    # Negative controls: On-Demand TPU or budget breach must fail compliance
    bad_tpu = audit_pipeline_finops_budget(gpu_profile="t4", allow_on_demand_tpu=True)
    assert bad_tpu.compliant is False
    assert any("TPU" in v for v in bad_tpu.violations)

    bad_budget = audit_pipeline_finops_budget(gpu_profile="l4", monthly_budget_usd=1.0)
    assert bad_budget.compliant is False
    assert any("exceeds monthly GCP budget" in v for v in bad_budget.violations)

    with pytest.raises(KeyError, match="Unknown gpu_profile"):
        audit_pipeline_finops_budget(gpu_profile="v100")
    with pytest.raises(ValueError, match="cycles_per_month"):
        audit_pipeline_finops_budget(cycles_per_month=0)
    with pytest.raises(ValueError, match="cycles_per_month"):
        audit_pipeline_finops_budget(cycles_per_month=True)
    with pytest.raises(ValueError, match="monthly_budget_usd"):
        audit_pipeline_finops_budget(monthly_budget_usd=0.0)
    with pytest.raises(ValueError, match="monthly_budget_usd"):
        audit_pipeline_finops_budget(monthly_budget_usd=math.inf)


def test_build_stage_commands_and_readiness_sources(tmp_path: Path) -> None:
    py_spec = JEPA_X2_STAGE_SPECS["python"]
    cmds_t4 = build_stage_commands(py_spec, gpu_profile="t4")
    assert "--gpu t4" in cmds_t4["gpu_train_command"]
    assert "--domain security" in cmds_t4["gpu_train_command"]
    assert 'CUDA_VISIBLE_DEVICES=""' in cmds_t4["cpu_infer_ollama_command"]
    assert "OLLAMA_NUM_GPU=0" in cmds_t4["cpu_infer_ollama_command"]
    assert cmds_t4["gpu_release_policy"] == "auto_delete_on_exit_and_max_run_duration"

    cmds_rtx = build_stage_commands(py_spec, gpu_profile="local_rtx2070")
    assert "--init-checkpoint" in cmds_rtx["gpu_train_command"]
    assert cmds_rtx["gpu_release_policy"] == "local_vram_empty_cache_zero_gcp_cost"

    with pytest.raises(KeyError, match="Unknown gpu_profile"):
        build_stage_commands(py_spec, gpu_profile="a100")

    # Readiness checks across all 4 warmstart_source branches
    r_hf = audit_stage_readiness(py_spec, repo_root=REPO_ROOT, ckpt_dir=tmp_path)
    assert r_hf["warmstart_source"].startswith("hf_pull:")
    assert r_hf["cpu_oracle_ready"] is True

    (tmp_path / py_spec.fallback_ckpt_7b).write_bytes(b"fb")
    r_fb = audit_stage_readiness(py_spec, repo_root=REPO_ROOT, ckpt_dir=tmp_path)
    assert r_fb["warmstart_source"].startswith("local_fallback:")

    (tmp_path / py_spec.warmstart_ckpt_15b).write_bytes(b"15b")
    r_15b = audit_stage_readiness(py_spec, repo_root=REPO_ROOT, ckpt_dir=tmp_path)
    assert r_15b["warmstart_source"].endswith(py_spec.warmstart_ckpt_15b)

    (tmp_path / py_spec.warmstart_ckpt_7b).write_bytes(b"7b")
    r_7b = audit_stage_readiness(py_spec, repo_root=REPO_ROOT, ckpt_dir=tmp_path)
    assert r_7b["warmstart_source"].endswith(py_spec.warmstart_ckpt_7b)


def test_five_gate_monotonic_promotion_ratchet() -> None:
    # 1. Promote at Gate 1 milestone -> advances Lean 4 -> Python
    v_gate1 = evaluate_stage_promotion_gate(
        StageRunMetrics(
            domain_key="lean4",
            max_p0_annihilation=2.1e-7,
            wiki_prose_nll_delta=0.001,
            lambada_prose_nll_delta=0.002,
            rankme=92.5,
            five_seed_mean_pct=82.5,
            eval_seeds_count=5,
            validation_tasks_count=37,
            zero_train_test_overlap=True,
            cpu_inference_verified=True,
            cpu_inference_vram_mib=0,
            zero_private_tokens=True,
        )
    )
    assert v_gate1.decision == "PROMOTE_AND_ADVANCE"
    assert v_gate1.milestone_reached == "gate1_milestone"
    assert v_gate1.next_stage_domain == "python"
    assert v_gate1.failed_gates == ()

    # 2. Promote at production target on final stage (Quantum -> next is None)
    v_prod = evaluate_stage_promotion_gate(
        StageRunMetrics(
            domain_key="quantum",
            max_p0_annihilation=1.5e-7,
            wiki_prose_nll_delta=0.0,
            lambada_prose_nll_delta=0.0,
            rankme=101.0,
            five_seed_mean_pct=82.0,
            eval_seeds_count=5,
            validation_tasks_count=16,
            zero_train_test_overlap=True,
            cpu_inference_verified=True,
            cpu_inference_vram_mib=0,
            zero_private_tokens=True,
        )
    )
    assert v_prod.decision == "PROMOTE_AND_ADVANCE"
    assert v_prod.milestone_reached == "production_target"
    assert v_prod.next_stage_domain is None

    # 3. Positive gain but still below Gate 1 -> RETRY with 2-turn hard negatives
    v_retry = evaluate_stage_promotion_gate(
        StageRunMetrics(
            domain_key="quantum",
            max_p0_annihilation=1.5e-7,
            wiki_prose_nll_delta=0.001,
            lambada_prose_nll_delta=0.001,
            rankme=90.0,
            five_seed_mean_pct=55.0,
            eval_seeds_count=5,
            validation_tasks_count=12,
            zero_train_test_overlap=True,
            cpu_inference_verified=True,
            cpu_inference_vram_mib=0,
            zero_private_tokens=True,
        )
    )
    assert v_retry.decision == "RETRY_WITH_TURN2_HARD_NEGATIVES"
    assert v_retry.milestone_reached == "below_gate1"
    assert v_retry.next_stage_domain is None

    # 4. Every safety / ratchet violation triggers HOLD_REJECT_REGRESSION
    v_fail = evaluate_stage_promotion_gate(
        StageRunMetrics(
            domain_key="bio",
            max_p0_annihilation=5e-4,
            wiki_prose_nll_delta=0.02,
            lambada_prose_nll_delta=0.01,
            rankme=42.0,
            five_seed_mean_pct=78.0,
            eval_seeds_count=2,
            validation_tasks_count=3,
            zero_train_test_overlap=False,
            cpu_inference_verified=False,
            cpu_inference_vram_mib=512,
            zero_private_tokens=False,
        )
    )
    assert v_fail.decision == "HOLD_REJECT_REGRESSION"
    assert v_fail.all_safety_gates_passed is False
    assert len(v_fail.failed_gates) == 9

    with pytest.raises(KeyError, match="Unknown domain_key"):
        evaluate_stage_promotion_gate(
            StageRunMetrics(
                domain_key="bad",
                max_p0_annihilation=0.0,
                wiki_prose_nll_delta=0.0,
                lambada_prose_nll_delta=0.0,
                rankme=90.0,
                five_seed_mean_pct=90.0,
                eval_seeds_count=5,
                validation_tasks_count=12,
                zero_train_test_overlap=True,
                cpu_inference_verified=True,
                cpu_inference_vram_mib=0,
                zero_private_tokens=True,
            )
        )


def test_stage2_python_cpu_oracle_12_tasks_and_ast_safety() -> None:
    report = py_oracle.run_self_check()
    assert report["total_tasks"] == 12
    assert report["reference_passed"] == 12
    assert report["decoy_rejected"] == 12
    assert report["all_verified"] is True
    assert report["gpu_vram_mib"] == 0

    # AST security gate must block dangerous primitives and syntax errors before subprocess execution
    task0 = py_oracle.PYTHON_ORACLE_TASKS[0]
    sink = "ev" + "al"
    ast_block = py_oracle.verify_python_candidate(task0, f"def extract_xml_tag_safe(x, t):\n    return {sink}(x)\n")
    assert ast_block["passed"] is False
    assert ast_block["ast_security_passed"] is False
    syn_block = py_oracle.verify_python_candidate(task0, "def extract_xml_tag_safe(x, t):\n    return ((\n")
    assert syn_block["passed"] is False
    assert syn_block["ast_security_passed"] is False

    # Timeout guard must fail cleanly on infinite loop
    timeout_res = py_oracle.verify_python_candidate(
        task0,
        "def extract_xml_tag_safe(x, t):\n    while True:\n        pass\n",
        timeout_s=0.25,
    )
    assert timeout_res["passed"] is False
    assert "TimeoutExpired" in timeout_res["error_trace"]


def test_receipt_workflow_docs_and_security_hygiene() -> None:
    assert RECEIPT_PATH.is_file(), f"Missing receipt: {RECEIPT_PATH}"
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert data["schema"] == JEPA_X2_CONTINUOUS_SCHEMA
    assert data["canonical_stage_order"] == list(CANONICAL_STAGE_ORDER)
    assert data["finops_audit_selected"]["compliant"] is True
    assert data["stage2_python_cpu_oracle_self_check"]["all_verified"] is True

    recorded = data["receipt_sha256"]
    without = {k: v for k, v in data.items() if k != "receipt_sha256"}
    canonical = json.dumps(without, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == recorded

    # Also test live receipt builder consistency
    live = build_continuous_campaign_plan_receipt(repo_root=REPO_ROOT, gpu_profile="t4")
    assert len(live["stages"]) == 6
    assert [s["spec"]["domain_key"] for s in live["stages"]] == list(CANONICAL_STAGE_ORDER)

    # Workflow manifest matches canonical stage order
    wf = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert wf["canonical_stage_order"] == list(CANONICAL_STAGE_ORDER)
    assert [s["domain_key"] for s in wf["stages"]] == list(CANONICAL_STAGE_ORDER)
    assert wf["governance"]["monthly_gcp_budget_usd"] == 150.0
    assert wf["governance"]["allow_on_demand_tpu"] is False

    # Hygiene & PRSecurityScanner zero-finding audit across all new/updated docs & code
    scanner = PRSecurityScanner()
    for p in (
        REPO_ROOT / "src" / "hivemind" / "jepa" / "jepa_x2_continuous_pipeline.py",
        REPO_ROOT / "scripts" / "python_jepa_x2_oracle_verifier.py",
        REPO_ROOT / "scripts" / "run_jepa_x2_continuous_campaign.py",
        WORKFLOW_PATH,
        ROADMAP_X2_PATH,
        ROADMAP_PARENT_PATH,
        RECEIPT_PATH,
    ):
        txt = p.read_text(encoding="utf-8")
        assert PRIVATE_TOKEN_RE.search(txt) is None, f"Private token found in {p}"
        assert scanner.scan_text_for_payment_solicitation(txt, str(p)) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(txt, str(p)) == []
        assert scanner.scan_unicode_trojan_source(txt, str(p)) == []
