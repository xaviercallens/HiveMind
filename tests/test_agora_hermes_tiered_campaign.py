# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Contract, monotonicity, FinOps & safety tests for the Agora Hermes tiered T4 campaign PR."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
PLAN_DOC = REPO_ROOT / "docs" / "AGORA_HERMES_TIERED_T4_CAMPAIGN_2026_12_17.md"
DISPATCH_JSON = REPO_ROOT / "artifacts" / "experiments" / "AGORA_HERMES_TIERED_DISPATCH_2026-12-17.json"
LAUNCHER_SH = REPO_ROOT / "scripts" / "launch_agora_hermes_tiered_campaign.sh"
SKILL_MD = REPO_ROOT / ".agents" / "skills" / "agora-hermes-tiered-campaign" / "SKILL.md"

PRIVATE_TOKEN_RE = re.compile(
    r"\b(?:veridial|sundial|optimal_energy|optimalenergyai|optimal_universality|"
    r"socrateai-numerica|numerica_repo|runux-ai-runtime)\b",
    re.IGNORECASE,
)


def test_tiered_dispatch_manifest_sha256_monotonicity_and_finops() -> None:
    assert DISPATCH_JSON.is_file()
    data = json.loads(DISPATCH_JSON.read_text(encoding="utf-8"))
    assert data["schema"] == "hivemind.agora_hermes.tiered_t4_dispatch/1"
    assert data["target_host"] == "socreateai-agora-hermes-node1"
    assert data["gcp_project"] == "gen-lang-client-0625573011"
    assert set(data["companion_prs"]) == {1176, 1177}

    finops = data["finops"]
    assert finops["monthly_gcp_budget_usd"] == 150.0
    assert finops["total_estimated_gpu_hours"] <= 20.0
    assert finops["total_estimated_spot_usd"] <= 5.0
    assert finops["allow_on_demand_tpu"] is False
    assert finops["min_free_vram_mib"] == 4300
    assert finops["protected_t4_dir"] == "/opt/hivemind/t4/"

    assert set(data["tiers"].keys()) == {"complex", "standard", "mature"}
    for tier_name, tier_block in data["tiers"].items():
        assert len(tier_block["targets"]) >= 3
        for row in tier_block["targets"]:
            w2, w3, w4 = float(row["wave2_gate"]), float(row["wave3_gate"]), float(row["wave4_target"])
            assert w2 < w3 < w4, f"Non-monotonic gates in {tier_name}/{row['id']}: {w2}, {w3}, {w4}"

    # Verify verified 7B warm-start filenames (never non-existent v2 names)
    ckpts = data["verified_warmstart_checkpoints_7b"]
    assert ckpts["rust_verus"] == "jepa_rustlm_7b_nf4_p0.pt"
    assert ckpts["quantum"] == "jepa_quantumlm_7b_nf4_p0.pt"
    assert ckpts["bio_fallback"] == "jepa_biolm_7b_nf4_p0.pt"

    # Verify canonical SHA-256 tamper-evident seal
    recorded = data["dispatch_sha256"]
    without = {k: v for k, v in data.items() if k != "dispatch_sha256"}
    canonical = json.dumps(without, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == recorded


def test_tiered_launcher_dry_run_and_safety_refusals() -> None:
    assert LAUNCHER_SH.is_file()
    res = subprocess.run(
        ["bash", str(LAUNCHER_SH), "--wave", "all", "--dry-run", "--auto-release-after"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=15.0, check=False,
    )
    assert res.returncode == 0, res.stderr
    for tok in ("Wave 1:", "Wave 2:", "Wave 3:", "Wave 4:", "mean_last_hybrid"):
        assert tok in res.stdout

    # Self-host guard on socreateai-agora-hermes-node1
    env_self = os.environ.copy()
    env_self["CAMPAIGN_HOST_OVERRIDE"] = "socreateai-agora-hermes-node1"
    self_res = subprocess.run(
        [
            "bash", str(LAUNCHER_SH), "--wave", "1", "--dry-run",
            "--python", "/opt/autoevolve-venv/bin/python", "--auto-release-after",
        ],
        cwd=REPO_ROOT, env=env_self, capture_output=True, text=True, timeout=15.0, check=False,
    )
    assert self_res.returncode == 0, self_res.stderr
    assert "[SELF-HOST GUARD]" in self_res.stdout
    assert "release_gcp_gpu_and_cpu_vms.sh --keep-t4 --dry-run" in self_res.stdout
    assert "Python Bin      : /opt/autoevolve-venv/bin/python" in self_res.stdout

    # Negative controls: protected dir, bad wave, bad steps
    bad_dir = subprocess.run(
        ["bash", str(LAUNCHER_SH), "--dry-run", "--output-dir", "/opt/hivemind/t4/evil"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=10.0, check=False,
    )
    assert bad_dir.returncode != 0 and "/opt/hivemind/t4/" in bad_dir.stderr
    assert subprocess.run(
        ["bash", str(LAUNCHER_SH), "--dry-run", "--wave", "9"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=10.0, check=False,
    ).returncode != 0
    assert subprocess.run(
        ["bash", str(LAUNCHER_SH), "--dry-run", "--run4-steps", "99999"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=10.0, check=False,
    ).returncode != 0


def test_tiered_campaign_skill_and_security_hygiene() -> None:
    assert PLAN_DOC.is_file()
    assert SKILL_MD.is_file()
    skill_txt = SKILL_MD.read_text(encoding="utf-8")
    assert skill_txt.startswith("---\nname: agora-hermes-tiered-campaign\n")
    for tool in ("gcp_finops_status", "jepa_x_status", "gcp_archive_state", "redis_stm_sync", "gcp_service_shutdown"):
        assert tool in skill_txt

    scanner = PRSecurityScanner()
    for p in (PLAN_DOC, DISPATCH_JSON, LAUNCHER_SH, SKILL_MD):
        txt = p.read_text(encoding="utf-8")
        assert PRIVATE_TOKEN_RE.search(txt) is None, f"Forbidden token in {p}"
        assert scanner.scan_text_for_payment_solicitation(txt, str(p)) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(txt, str(p)) == []
        assert scanner.scan_unicode_trojan_source(txt, str(p)) == []
