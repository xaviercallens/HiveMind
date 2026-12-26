# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Integrity, SHA-256 seal, governance, and privacy tests for the Dec 29 SADL & INTACT preregistration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
PREREG_JSON = ROOT / "artifacts" / "experiments" / "PREREG_E_JEPAX_SADL_INTACT_2026-12-29.json"
PREREG_MD = ROOT / "docs" / "E_JEPAX_SADL_INTACT_DEC29_PREREGISTRATION.md"


def test_dec29_preregistration_sha256_seal_and_schedule() -> None:
    raw = json.loads(PREREG_JSON.read_text(encoding="utf-8"))
    recorded_sha = raw["config_sha256"]
    body = {k: v for k, v in raw.items() if k != "config_sha256"}
    recomputed = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    assert recorded_sha == recomputed

    assert raw["status"] == "registered_not_run"
    assert raw["hardware_used_so_far"]["t4_gpu_used_mib"] == 0
    assert raw["scheduled_gpu_window_utc"]["target_date"] == "2026-12-29"
    assert raw["scheduled_gpu_window_utc"]["owner_go_required"] is True
    assert raw["scheduled_gpu_window_utc"]["agora_t4_label_set_now"] is False


def test_dec29_preregistration_epistemic_boundaries_and_t4_guardrails() -> None:
    raw = json.loads(PREREG_JSON.read_text(encoding="utf-8"))
    excluded_ids = {item["id"] for item in raw["excluded_unverified_sources"]}
    assert "INTACT-Zero" in excluded_ids

    included_ids = {item["id"] for item in raw["upstream_references"]}
    assert {"SADL", "INTACT", "360-JEPA"}.issubset(included_ids)

    assert len(raw["seeds"]) == 3
    assert raw["specialist_registry_invariant"] == len(JEPA_X_SPECIALIST_REGISTRY) == 11

    guards = raw["gcp_t4_guardrails"]
    assert guards["provisioning_model"] == "SPOT"
    assert guards["static_ip_attached"] is False
    assert guards["min_free_vram_mib"] >= 4_300
    assert guards["protected_dir_forbidden"] == "/opt/hivemind/t4"
    assert not str(guards["work_dir"]).startswith("/opt/hivemind/t4")
    assert guards["require_cuda_active"] is True
    assert guards["require_autostop_armed"] is True
    assert guards["producer"] != guards["verifier"]


def test_dec29_preregistration_files_pass_privacy_and_ast_security() -> None:
    scanner = PRSecurityScanner()
    for path in (PREREG_JSON, PREREG_MD, Path(__file__)):
        text = path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == [], f"Privacy leak in {path.name}"
        if path.suffix == ".py":
            assert scanner.scan_python_ast_security(str(path.relative_to(ROOT)), text) == []
