# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Pre-dispatch CPU verification for T4 Micro-Slot 4 (`t4_job: biolm`, ASH v1.0.0 PR #55)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "artifacts/experiments/PREREG_T4_MICRO_SLOT4_BIOLM_2026-12-26.json"


def test_t4_micro_slot4_biolm_contract_and_integrity() -> None:
    assert len(JEPA_X_SPECIALIST_REGISTRY) == 11
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert data["t4_job"] == "biolm"
    assert data["required_free_vram_mib"] == 7800
    assert data["t4_free_vram_floor_mib"] == 4300
    assert data["ash_v100_pr55_cuda_preflight_required"] is True
    assert data["window_utc"] == [7, 16]
    assert data["gates"]["backend_must_be"] == "cuda_t4"
    assert data["gates"]["peak_cuda_allocated_mib_gt"] == 0

    sealed_sha = data["config_sha256"]
    body = {k: v for k, v in data.items() if k != "config_sha256"}
    expected = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    assert sealed_sha == expected


def test_t4_micro_slot4_biolm_security_and_privacy() -> None:
    scanner = PRSecurityScanner()
    rel = str(Path(__file__).relative_to(REPO_ROOT))
    text = Path(__file__).read_text(encoding="utf-8")
    assert scanner.scan_python_ast_security(rel, text) == []
    assert scanner.scan_text_for_payment_solicitation(text, rel) == []
    assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
    assert scanner.scan_unicode_trojan_source(text, rel) == []
    assert scan_text_for_privacy_leaks(MANIFEST_PATH.read_text(encoding="utf-8")) == []
    assert scan_text_for_privacy_leaks(text) == []
