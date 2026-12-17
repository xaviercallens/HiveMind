# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Contract & guardrail tests for the Claude Code JEPA-X^2 Rust/Bio/Quantum T4 campaign dispatch PR."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
HANDOFF_DOC = REPO_ROOT / "docs" / "CLAUDE_CODE_HANDOFF_JEPA_X2_T4_CAMPAIGN_2026_12_16.md"
DISPATCH_JSON = REPO_ROOT / "artifacts" / "experiments" / "CLAUDE_CODE_T4_CAMPAIGN_DISPATCH_2026-12-16.json"
LAUNCHER_SH = REPO_ROOT / "scripts" / "launch_jepa_x2_t4_campaign.sh"

PRIVATE_TOKEN_RE = re.compile(
    r"\b(?:veridial|sundial|optimal_energy|optimalenergyai|optimal_universality|"
    r"socrateai-numerica|numerica_repo|runux-ai-runtime)\b",
    re.IGNORECASE,
)


def test_dispatch_manifest_rust_bio_quantum_honest_auroc_and_sha256() -> None:
    assert DISPATCH_JSON.is_file()
    data = json.loads(DISPATCH_JSON.read_text(encoding="utf-8"))
    assert data["schema"] == "hivemind.claude_code.t4_campaign_dispatch/1"
    assert data["target_agent"] == "claude_code"
    assert data["target_host"] == "socreateai-agora-hermes-node1"
    assert data["gcp_project"] == "gen-lang-client-0625573011"
    assert data["campaign_focus"] == "jepa_x2_rust_bio_quantum_honest_auroc"
    assert data["active_stage_order"] == ["rust_verus", "bio", "quantum"]
    assert [s["domain_key"] for s in data["stages"]] == ["rust_verus", "bio", "quantum"]

    # Honest AUROC contract enforced for all 3 active domains
    auroc_policy = data["honest_auroc_contract"]
    assert auroc_policy["min_heldout_pairs"] >= 48
    assert auroc_policy["min_positives"] >= 24
    assert auroc_policy["min_hard_negatives"] >= 24
    assert auroc_policy["bootstrap_resamples"] >= 10000
    assert auroc_policy["require_paired_baseline_vs_treatment_ci"] is True
    assert auroc_policy["forbid_file_presence_points"] is True
    assert auroc_policy["forbid_n8_headline_auroc"] is True

    stages_by_key = {st["domain_key"]: st for st in data["stages"]}
    assert stages_by_key["rust_verus"]["warmstart_ckpt_7b"] == "jepa_rustlm_7b_nf4_p0.pt"
    assert stages_by_key["quantum"]["warmstart_ckpt_7b"] == "jepa_quantumlm_7b_nf4_p0.pt"
    assert stages_by_key["bio"]["warmstart_ckpt_7b_fallback"] == "jepa_biolm_7b_nf4_p0.pt"

    for st in data["stages"]:
        assert st["honest_auroc_gate1"] < st["honest_auroc_target"]
        assert st["honest_auroc_ci_lo_gate1"] < st["honest_auroc_gate1"]
        assert st["max_gpu_seconds"] <= 10800
        assert st["warmstart_hf_repo"].startswith("callensxavier/")

    # Hard AGENTS.md constraints present in dispatch contract
    hc = data["hard_constraints"]
    assert hc["protected_t4_dir"] == "/opt/hivemind/t4/"
    assert hc["min_free_vram_mib"] == 4300
    assert hc["t4_amp_policy"] == "float16_fp32_master"
    assert hc["cpu_inference_vram_mib"] == 0
    assert hc["monthly_gcp_budget_usd"] == 150.0
    assert hc["allow_on_demand_tpu"] is False
    assert hc["release_vms_on_completion"] is True

    # SHA-256 tamper-evidence check
    recorded = data["dispatch_sha256"]
    without = {k: v for k, v in data.items() if k != "dispatch_sha256"}
    canonical = json.dumps(without, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == recorded


def test_t4_campaign_launcher_dry_run_and_safety_refusals() -> None:
    assert LAUNCHER_SH.is_file()

    # 1. Default focused Rust -> Bio -> Quantum + auto-release dry-run succeeds cleanly on CPU
    ok_res = subprocess.run(
        ["bash", str(LAUNCHER_SH), "--dry-run", "--scale", "7b", "--auto-release-after"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert ok_res.returncode == 0, f"dry-run failed: {ok_res.stderr}"
    for token in (
        "Stage rust_verus",
        "Stage bio",
        "Stage quantum",
        "Honest AUROC",
        "jepa_rustlm_7b_nf4_p0.pt",
        "jepa_quantumlm_7b_nf4_p0.pt",
    ):
        assert token in ok_res.stdout
    assert "Stage phys" not in ok_res.stdout  # PhysLM already met in PR #1172

    # 2. Negative control: touching /opt/hivemind/t4/ MUST be refused fail-closed
    bad_dir = subprocess.run(
        ["bash", str(LAUNCHER_SH), "--dry-run", "--output-dir", "/opt/hivemind/t4/evil"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    assert bad_dir.returncode != 0
    assert "protected directory /opt/hivemind/t4/" in bad_dir.stderr

    # 3. Negative control: exceeding 6h (21600s) FinOps ceiling MUST be refused
    bad_budget = subprocess.run(
        ["bash", str(LAUNCHER_SH), "--dry-run", "--stage", "quantum", "--gpu-budget-seconds", "30000"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    assert bad_budget.returncode != 0
    assert "FinOps ceiling" in bad_budget.stderr

    # 4. Negative control: unknown stage MUST be refused
    bad_stage = subprocess.run(
        ["bash", str(LAUNCHER_SH), "--dry-run", "--stage", "nonexistent"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    assert bad_stage.returncode != 0

    # 5. Self-host guard (Claude Code PR #1173 review blocker #2): running on socreateai-agora-hermes-node1
    #    MUST auto-enable --keep-t4 so the active T4 host / HiveMind daemon is never self-stopped.
    import os

    env_self = os.environ.copy()
    env_self["CAMPAIGN_HOST_OVERRIDE"] = "socreateai-agora-hermes-node1"
    self_host = subprocess.run(
        [
            "bash",
            str(LAUNCHER_SH),
            "--dry-run",
            "--stage",
            "rust_verus",
            "--python",
            "/opt/autoevolve-venv/bin/python",
            "--auto-release-after",
        ],
        cwd=REPO_ROOT,
        env=env_self,
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    assert self_host.returncode == 0, f"self-host guard dry-run failed: {self_host.stderr}"
    assert "[SELF-HOST GUARD]" in self_host.stdout
    assert "release_gcp_gpu_and_cpu_vms.sh --keep-t4 --dry-run" in self_host.stdout
    assert "Python Bin      : /opt/autoevolve-venv/bin/python" in self_host.stdout
    assert "score_jepa_x2_honest_auroc.py" in self_host.stdout


SKILL_MD = REPO_ROOT / ".agents" / "skills" / "jepa-x2-t4-campaign-ops" / "SKILL.md"


def test_handoff_docs_and_launcher_security_hygiene() -> None:
    assert HANDOFF_DOC.is_file()
    assert SKILL_MD.is_file()
    skill_txt = SKILL_MD.read_text(encoding="utf-8")
    assert skill_txt.startswith("---\nname: jepa-x2-t4-campaign-ops\n")
    for mcp_tool in (
        "gcp_finops_status",
        "jepa_x_status",
        "jepa_x_train",
        "jepa_x_infer",
        "redis_stm_sync",
        "gcp_archive_state",
        "gcp_service_shutdown",
    ):
        assert mcp_tool in skill_txt

    dispatch = json.loads(DISPATCH_JSON.read_text(encoding="utf-8"))
    assert dispatch["mcp_control_center_flow"]["server_name"] == "gcp-control-center"
    assert "gcp_service_shutdown" in dispatch["mcp_control_center_flow"]["shutdown_tools"]

    scanner = PRSecurityScanner()
    for p in (HANDOFF_DOC, DISPATCH_JSON, LAUNCHER_SH, SKILL_MD):
        txt = p.read_text(encoding="utf-8")
        assert PRIVATE_TOKEN_RE.search(txt) is None, f"Private token found in {p}"
        assert scanner.scan_text_for_payment_solicitation(txt, str(p)) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(txt, str(p)) == []
        assert scanner.scan_unicode_trojan_source(txt, str(p)) == []
