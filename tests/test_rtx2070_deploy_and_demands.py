# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the cross-platform RTX 2070 HiveMind + ASH kit (Bash, PowerShell, GPU lease, demands)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.router.catalog import TIERS
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
SH_LAUNCHER = ROOT / "deploy" / "rtx2070" / "start_rtx2070_hivemind_node.sh"
PS1_LAUNCHER = ROOT / "deploy" / "rtx2070" / "Start-Rtx2070HiveMindNode.ps1"
LEASE_HELPER = ROOT / "deploy" / "rtx2070" / "rtx2070_gpu_lease.py"
README = ROOT / "deploy" / "rtx2070" / "README.md"
DEMANDS_JSON = ROOT / "artifacts" / "experiments" / "RTX2070_AGORA_SWARM_DEMANDS_2026-12-28.json"
DEMANDS_DOC = ROOT / "docs" / "RTX2070_HIVEMIND_DEPLOY_AND_AGORA_DEMANDS_2026-12-28.md"


def test_rtx2070_demands_manifest_seal_vram_caps_and_catalog_tiers() -> None:
    raw = json.loads(DEMANDS_JSON.read_text(encoding="utf-8"))
    recorded = raw["manifest_sha256"]
    body = {k: v for k, v in raw.items() if k != "manifest_sha256"}
    recomputed = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    assert recorded == recomputed and recorded in DEMANDS_DOC.read_text(encoding="utf-8")

    hw, gov = raw["target_hardware"], raw["governance"]
    assert (hw["total_vram_mib"], hw["min_free_vram_mib"], hw["max_usable_vram_mib"]) == (8192, 1536, 6656)
    assert hw["fp8_supported"] is False and hw["gcp_hourly_cost_usd"] == 0.0
    assert hw["required_ollama_env"] == {"OLLAMA_CONTEXT_LENGTH": 8192, "OLLAMA_MAX_LOADED_MODELS": 1}
    assert all(gov[k] is True for k in ("owner_merge_only", "producer_ne_verifier",
               "x4_test_split_162_untouched_without_owner_go", "loop1_anchors_excluded_outside_loop", "no_tier_self_promoted"))

    catalog_ids = {t.tier_id for t in TIERS}
    assert set(raw["deployment_kit"]["catalog_tiers_used"]) <= catalog_ids
    assert "crowd-v1" in raw["deployment_kit"]["catalog_tiers_used"]
    assert [d["demand_id"] for d in raw["demands"]] == ["RTX-D1", "RTX-D2", "RTX-D3", "RTX-D4", "RTX-D5"]
    assert all(d["peak_vram_mib_est"] <= hw["max_usable_vram_mib"] and d["profile"] in raw["deployment_kit"]["supported_profiles"]
               for d in raw["demands"])


@pytest.mark.parametrize("profile", ["moe-inference", "coder", "sub4gb", "qwen35"])
def test_rtx2070_bash_launcher_dry_run_and_crowd_v1_routing(profile: str) -> None:
    assert subprocess.run(["bash", "-n", str(SH_LAUNCHER)], check=False, capture_output=True).returncode == 0
    proc = subprocess.run(["bash", str(SH_LAUNCHER), "--profile", profile, "--route-crowd-v1", "--dry-run"],
                          check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    for tok in ("OLLAMA_CONTEXT_LENGTH=8192", "OLLAMA_MAX_LOADED_MODELS=1", "--min-free-vram-mib 1536",
                "--host 127.0.0.1", "hf.co/Vxtzq/Crowd-v1=http://127.0.0.1:8791", "--pinned-vram-mib 1200"):
        assert tok in proc.stdout
    assert "gpt-oss:20b" not in proc.stdout and "qwen3-coder:30b" not in proc.stdout
    if profile == "moe-inference":
        assert "granite-moe=granite3.1-moe:3b" in proc.stdout
    assert subprocess.run(["bash", str(SH_LAUNCHER), "--profile", "bad", "--dry-run"], check=False).returncode == 2
    assert subprocess.run(["bash", str(SH_LAUNCHER), "--context-tokens", "2048", "--dry-run"], check=False).returncode == 2


def test_rtx2070_powershell_and_gpu_lease_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ps1 = PS1_LAUNCHER.read_text(encoding="utf-8")
    for tok in ("moe-inference", "granite3.1-moe:3b", "OLLAMA_CONTEXT_LENGTH", "OLLAMA_MAX_LOADED_MODELS",
                "--min-free-vram-mib", "1536", "127.0.0.1", "hf.co/Vxtzq/Crowd-v1", "HIVEMIND_API_KEY", "Stop-Process"):
        assert tok in ps1
    assert "gpt-oss:20b" not in ps1 and "qwen3-coder:30b" not in ps1

    lock = tmp_path / "rtx2070.lock"
    monkeypatch.setenv("RTX2070_LEASE_FILE", str(lock))
    spec = importlib.util.spec_from_file_location("rtx2070_gpu_lease", LEASE_HELPER)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    assert mod.status()["held"] is False and mod.wait_and_acquire("h1", "t", ttl_s=60, timeout_s=1) is True
    assert mod.try_acquire("h2", "conflict", ttl_s=60) is False and mod.status()["holder"] == "h1"
    assert mod.release("h2") is False and mod.release("h1") is True and mod.status()["held"] is False

    env = {**os.environ, "RTX2070_LEASE_FILE": str(lock)}
    assert subprocess.run([sys.executable, str(LEASE_HELPER), "acquire", "--holder", "cli-h", "--ttl", "30"], env=env, check=False).returncode == 0
    assert subprocess.run([sys.executable, str(LEASE_HELPER), "acquire", "--holder", "cli-x", "--ttl", "30"], env=env, check=False).returncode == 1
    assert subprocess.run([sys.executable, str(LEASE_HELPER), "release", "--holder", "cli-h"], env=env, check=False).returncode == 0


def test_rtx2070_kit_privacy_and_security_clean() -> None:
    scanner = PRSecurityScanner()
    for path in (SH_LAUNCHER, PS1_LAUNCHER, LEASE_HELPER, README, DEMANDS_JSON, DEMANDS_DOC, Path(__file__)):
        rel, text = str(path.relative_to(ROOT)), path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == [] and scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []
        if path.suffix == ".py":
            assert scanner.scan_python_ast_security(rel, text) == []
