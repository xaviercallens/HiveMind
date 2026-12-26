# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only unit tests for Mistral 5 quantized GPU serving planner & HiveMind-optimized Senior adapter."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.mistral5_feasibility import DeploymentMode
from hivemind.jepa.mistral5_gpu_serving import (
    CAPABLE_GPU_ENVIRONMENTS,
    MISTRAL5_GPU_PLAN_SCHEMA,
    Mistral5SeniorAdapter,
    build_all_gpu_serving_plans,
    compute_gpu_serving_plan,
    compute_kv_codec_comparison_mib,
    extract_code_candidate,
    select_adaptive_reasoning_effort,
    strip_reasoning_trace,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_kv_codec_comparison_exposes_exact_e8_and_a2_geometry() -> None:
    cmp_nano = compute_kv_codec_comparison_mib("nemochonk-nano-95b", context_tokens=32_768)
    assert cmp_nano["head_dim"] == 256
    assert cmp_nano["e8_blocks_per_head"] == 32
    assert cmp_nano["a2_rope_pairs_per_head"] == 128
    assert cmp_nano["fp8_q8_kv_plus_state_mib"] == 384.0
    assert cmp_nano["fp16_kv_plus_state_mib"] == 512.0
    assert cmp_nano["hivemind_e8_lattice_experimental_kv_mib"] < 128.0
    assert "experimental" in cmp_nano["e8_status"]

    with pytest.raises(ValueError, match="e8_bits_per_dim"):
        compute_kv_codec_comparison_mib("nemochonk-nano-95b", e8_bits_per_dim=0.0)


def test_adaptive_reasoning_effort_and_think_stripping() -> None:
    low = select_adaptive_reasoning_effort(escalation_reason="gwaya_rejected", domain="python", trap_score=0.1, turn=1)
    assert low["reasoning_effort"] == "low"
    assert low["sampling"]["min_p"] == 0.005

    high_dom = select_adaptive_reasoning_effort(escalation_reason="gwaya_rejected", domain="quantum", trap_score=0.2, turn=1)
    assert high_dom["reasoning_effort"] == "high"

    high_veto = select_adaptive_reasoning_effort(escalation_reason="judge_veto", domain="python", trap_score=0.1, turn=1)
    assert high_veto["reasoning_effort"] == "high"

    max_turn2 = select_adaptive_reasoning_effort(escalation_reason="gwaya_rejected", domain="python", trap_score=0.1, turn=2)
    assert max_turn2["reasoning_effort"] == "max"

    max_trap = select_adaptive_reasoning_effort(escalation_reason="gwaya_rejected", domain="python", trap_score=0.85, turn=1)
    assert max_trap["reasoning_effort"] == "max"

    with pytest.raises(ValueError, match="turn"):
        select_adaptive_reasoning_effort(escalation_reason="x", domain="python", turn=0)
    with pytest.raises(ValueError, match="trap_score"):
        select_adaptive_reasoning_effort(escalation_reason="x", domain="python", trap_score=1.5)

    raw = "<think>long reasoning cycle</think>\n```python\ndef add(a, b):\n    return a + b\n```"
    assert "<think>" not in strip_reasoning_trace(raw)
    assert extract_code_candidate(raw) == "def add(a, b):\n    return a + b"
    assert extract_code_candidate("plain_code()") == "plain_code()"


def test_gpu_serving_plans_enforce_license_mtp_and_offload_flags() -> None:
    p_pro6000 = compute_gpu_serving_plan("rtx-pro-6000-96gb", enable_mtp=True, enable_vision=False)
    assert p_pro6000["env"]["engine"] == "vllm-mistral"
    assert "--speculative-config" in p_pro6000["launch_argv"]
    assert "--limit-mm-per-prompt" in p_pro6000["launch_argv"]
    assert p_pro6000["memory_budget"]["max_parallel_gwaya_rollouts"] >= 8
    assert p_pro6000["gcp_cost_governance"]["t4_gpu_used_mib"] == 0

    p_5090 = compute_gpu_serving_plan("rtx5090-32gb-128gb-hybrid", enable_vision=True)
    assert p_5090["env"]["engine"] == "llama-server"
    assert "-ot" in p_5090["launch_argv"]
    assert "--mmproj" in p_5090["launch_argv"]
    assert p_5090["memory_budget"]["cpu_offloaded_experts_gib"] > 40.0

    p_dual3090 = compute_gpu_serving_plan("dual-rtx3090-48gb")
    assert "--tensor-split" in p_dual3090["launch_argv"]
    assert "1,1" in p_dual3090["launch_argv"]

    p_flash = compute_gpu_serving_plan("cluster-4xh200-flash-spot")
    assert "--tensor-parallel-size" in p_flash["launch_argv"]
    assert p_flash["gcp_cost_governance"]["cloud_spot_required"] is True

    with pytest.raises(KeyError, match="Unknown GPU environment"):
        compute_gpu_serving_plan("nonexistent-gpu")

    with pytest.raises(PermissionError, match="Section 2\\(i\\)"):
        compute_gpu_serving_plan("h100-80gb-spot", expose_raw_third_party_api=True)

    with pytest.raises(PermissionError, match="Section 2\\(i\\)"):
        compute_gpu_serving_plan("h100-80gb-spot", deployment_mode=DeploymentMode.THIRD_PARTY_SELF_HOSTED_MAAS)


def test_optimized_frontier_adapter_2turn_gwaya_repair_and_nearmiss_dpo_harvest() -> None:
    # Refuses unauthorized public MaaS at construction time
    with pytest.raises(PermissionError, match="Section 2\\(i\\)"):
        Mistral5SeniorAdapter(expose_raw_third_party_api=True)
    with pytest.raises(ValueError, match="max_turns"):
        Mistral5SeniorAdapter(max_turns=0)

    seen_payloads: list[dict] = []

    def loopback_chat_handler(payload: dict) -> dict:
        seen_payloads.append(payload)
        if len(seen_payloads) == 1:
            # Turn 1 emits a forbidden stub inside <think>...</think> -> rejected by GWAYA AST audit
            return {
                "choices": [
                    {
                        "message": {
                            "content": "<think>internal loop</think>\n```python\ndef square_sum(xs):\n    pass\n```"
                        }
                    }
                ]
            }
        # Turn 2 returns a clean verified implementation
        return {
            "choices": [
                {
                    "message": {
                        "content": "<think>fixed after verifier trace</think>\n```python\ndef square_sum(xs):\n    return sum(x * x for x in xs)\n```"
                    }
                }
            ]
        }

    def oracle_check(_task: dict, code: str) -> tuple[bool, str]:
        return ("sum(x * x" in code, "wrong formula")

    adapter = Mistral5SeniorAdapter(
        transport=loopback_chat_handler,
        oracle_verifier=oracle_check,
        max_turns=2,
    )
    task = {
        "task_id": "T-Q-01",
        "domain": "quantum",
        "language": "python",
        "prompt": "Write a Python function def square_sum(xs) returning sum of squares for state amplitudes.",
        "junior_code": "def square_sum(xs):\n    return sum(xs)",
    }
    res = adapter.solve(task, reason="gwaya_rejected", trap_score=0.25)
    assert res["frontier_called"] is True
    assert res["gwaya_ast_verified"] is True
    assert res["turns_used"] == 2
    assert seen_payloads[0]["reasoning_effort"] == "high"
    assert seen_payloads[1]["reasoning_effort"] == "max"
    # Verify prior <think> reasoning trace was stripped before Turn-2 repair
    assert "<think>" not in seen_payloads[1]["messages"][1]["content"]
    assert res["dpo_pair_harvested"] is True
    assert len(adapter.harvested_dpo_pairs) == 1
    assert adapter.harvested_dpo_pairs[0]["license_clause"].startswith("Section 3(a)")

    # Oracle failure stays fail-closed even when AST is clean
    def always_wrong_oracle(_task: dict, _code: str) -> tuple[bool, str]:
        return (False, "failed hidden unit test")

    def clean_code_handler(_payload: dict) -> dict:
        return {"choices": [{"message": {"content": "def square_sum(xs):\n    return sum(xs)"}}]}

    strict_adapter = Mistral5SeniorAdapter(
        transport=clean_code_handler,
        oracle_verifier=always_wrong_oracle,
        max_turns=1,
    )
    strict_res = strict_adapter.solve(task, reason="gwaya_rejected")
    assert strict_res["gwaya_ast_verified"] is False
    assert strict_res["code"] == ""

    # Trivial stub junior_code is ignored by near-miss DPO harvester without crashing
    stub_junior_task = dict(task, task_id="T-Q-02", junior_code="def square_sum(xs):\n    pass")
    stub_res = Mistral5SeniorAdapter(transport=clean_code_handler, max_turns=1).solve(
        stub_junior_task, reason="gwaya_rejected"
    )
    assert stub_res["gwaya_ast_verified"] is True
    assert stub_res["dpo_pair_harvested"] is False

    # Transport error path stays fail-closed (never marks verified)
    def timeout_chat_handler(_payload: dict) -> dict:
        raise TimeoutError("simulated timeout")

    broken = Mistral5SeniorAdapter(transport=timeout_chat_handler, max_turns=2)
    fail_res = broken.solve(task, reason="judge_veto")
    assert fail_res["gwaya_ast_verified"] is False
    assert fail_res["code"] == ""


def test_cli_script_master_plan_shell_emit_and_security_privacy_hygiene(tmp_path: Path) -> None:
    master = build_all_gpu_serving_plans()
    assert master["schema"] == MISTRAL5_GPU_PLAN_SCHEMA
    assert master["t4_gpu_used_mib"] == 0
    assert master["specialist_registry_count"] == 11
    assert master["environments_count"] == len(CAPABLE_GPU_ENVIRONMENTS)

    receipt_path = tmp_path / "gpu_plan_receipt.json"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_mistral5_gpu_env.py"), "--receipt", str(receipt_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    saved = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert saved["receipt_sha256"] == master["receipt_sha256"]

    sh_path = tmp_path / "launch_pro6000.sh"
    proc_sh = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_mistral5_gpu_env.py"),
            "--profile",
            "rtx-pro-6000-96gb",
            "--emit-shell-script",
            str(sh_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_sh.returncode == 0, proc_sh.stderr
    sh_txt = sh_path.read_text(encoding="utf-8")
    assert "vllm serve" in sh_txt
    assert "127.0.0.1" in sh_txt

    scanner = PRSecurityScanner()
    for rel in (
        "src/hivemind/jepa/mistral5_gpu_serving.py",
        "scripts/prepare_mistral5_gpu_env.py",
        "docs/MISTRAL5_GPU_DEPLOYMENT_OPTIMIZATION_GUIDE_2026-12-24.md",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(txt) == [], f"privacy leak in {rel}"
        if rel.endswith(".py"):
            assert scanner.scan_python_ast_security(rel, txt) == [], f"AST finding in {rel}"
