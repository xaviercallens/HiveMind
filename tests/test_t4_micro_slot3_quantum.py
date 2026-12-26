# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Integrity and safety tests for 10-15 min T4 Micro-Slot 3 (Christmas QuantumLM via ASH)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
SLOT_JSON = ROOT / "artifacts" / "experiments" / "PREREG_T4_MICRO_SLOT3_QUANTUM_2026-12-26.json"
SLOT_MD = ROOT / "docs" / "T4_MICRO_SLOT3_QUANTUM_CHRISTMAS_CHECK_2026-12-26.md"
ALLOWED_ASH_T4_JOBS = {"jepa_x", "gwaya", "gwen", "quantumlm", "biolm"}


def test_t4_micro_slot3_quantum_seal_budget_and_guardrails() -> None:
    raw = json.loads(SLOT_JSON.read_text(encoding="utf-8"))
    body = {k: v for k, v in raw.items() if k != "config_sha256"}
    recomputed = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    assert raw["config_sha256"] == recomputed
    assert raw["t4_job"] in ALLOWED_ASH_T4_JOBS
    assert raw["t4_job"] == "quantumlm"
    assert raw["t4_gpu_used_mib_at_registration"] == 0
    assert 1 <= raw["budget"]["max_wall_minutes"] <= 15
    assert raw["guardrails"]["min_free_vram_mib"] >= 4_300
    assert raw["guardrails"]["protected_dir_forbidden"] == "/opt/hivemind/t4"
    assert raw["guardrails"]["forbid_tuning_on_spent_dpo_v4_heldout"] is True
    assert raw["guardrails"]["producer"] != raw["guardrails"]["verifier"]
    assert len(JEPA_X_SPECIALIST_REGISTRY) == 11


def test_t4_micro_slot3_quantum_privacy_and_ast_security() -> None:
    scanner = PRSecurityScanner()
    for path in (SLOT_JSON, SLOT_MD, Path(__file__)):
        text = path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == []
        if path.suffix == ".py":
            assert scanner.scan_python_ast_security(str(path.relative_to(ROOT)), text) == []
