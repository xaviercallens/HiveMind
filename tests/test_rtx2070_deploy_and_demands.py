# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Integrity, dry-run launcher, catalog-tier, VRAM-cap, and security tests for the RTX 2070 HiveMind + ASH kit."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.router.catalog import TIERS
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "deploy" / "rtx2070" / "start_rtx2070_hivemind_node.sh"
README = ROOT / "deploy" / "rtx2070" / "README.md"
DEMANDS_JSON = ROOT / "artifacts" / "experiments" / "RTX2070_AGORA_SWARM_DEMANDS_2026-12-28.json"
DEMANDS_DOC = ROOT / "docs" / "RTX2070_HIVEMIND_DEPLOY_AND_AGORA_DEMANDS_2026-12-28.md"


def test_rtx2070_demands_manifest_seal_vram_caps_and_catalog_tiers() -> None:
    raw = json.loads(DEMANDS_JSON.read_text(encoding="utf-8"))
    recorded = raw["manifest_sha256"]
    body = {k: v for k, v in raw.items() if k != "manifest_sha256"}
    recomputed = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    assert recorded == recomputed
    assert recorded in DEMANDS_DOC.read_text(encoding="utf-8")

    hw = raw["target_hardware"]
    assert hw["total_vram_mib"] == 8192
    assert hw["min_free_vram_mib"] == 1536
    assert hw["max_usable_vram_mib"] == 6656
    assert hw["fp8_supported"] is False
    assert hw["gcp_hourly_cost_usd"] == 0.0
    assert hw["required_ollama_env"]["OLLAMA_CONTEXT_LENGTH"] == 8192
    assert hw["required_ollama_env"]["OLLAMA_MAX_LOADED_MODELS"] == 1

    gov = raw["governance"]
    assert gov["owner_merge_only"] is True
    assert gov["producer_ne_verifier"] is True
    assert gov["x4_test_split_162_untouched_without_owner_go"] is True
    assert gov["loop1_anchors_excluded_outside_loop"] is True
    assert gov["no_tier_self_promoted"] is True

    catalog_ids = {t.tier_id for t in TIERS}
    for tier_id in raw["deployment_kit"]["catalog_tiers_used"]:
        assert tier_id in catalog_ids, f"Unknown catalog tier: {tier_id}"

    demands = raw["demands"]
    assert [d["demand_id"] for d in demands] == ["RTX-D1", "RTX-D2", "RTX-D3", "RTX-D4", "RTX-D5"]
    for d in demands:
        assert d["peak_vram_mib_est"] <= hw["max_usable_vram_mib"]
        assert d["profile"] in raw["deployment_kit"]["supported_profiles"]


@pytest.mark.parametrize("profile", ["coder", "sub4gb", "qwen35"])
def test_rtx2070_launcher_syntax_and_dry_run_profiles(profile: str) -> None:
    syntax = subprocess.run(["bash", "-n", str(LAUNCHER)], check=False, capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    proc = subprocess.run(
        ["bash", str(LAUNCHER), "--profile", profile, "--dry-run"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OLLAMA_CONTEXT_LENGTH=8192" in proc.stdout
    assert "OLLAMA_MAX_LOADED_MODELS=1" in proc.stdout
    assert "--min-free-vram-mib 1536" in proc.stdout
    assert "--context-tokens 8192" in proc.stdout
    assert "--host 127.0.0.1" in proc.stdout


def test_rtx2070_launcher_refuses_bad_profile_and_low_context() -> None:
    bad_prof = subprocess.run(
        ["bash", str(LAUNCHER), "--profile", "unknown", "--dry-run"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad_prof.returncode == 2

    bad_ctx = subprocess.run(
        ["bash", str(LAUNCHER), "--profile", "coder", "--context-tokens", "2048", "--dry-run"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad_ctx.returncode == 2


def test_rtx2070_kit_privacy_and_security_clean() -> None:
    scanner = PRSecurityScanner()
    for path in (LAUNCHER, README, DEMANDS_JSON, DEMANDS_DOC, Path(__file__)):
        rel = str(path.relative_to(ROOT))
        text = path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == [], f"Privacy leak in {rel}"
        assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []
        if path.suffix == ".py":
            assert scanner.scan_python_ast_security(rel, text) == []
