# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for HiveMind's modest-step ratchet, disjoint holdout pool guard, and GPU floor auditor."""

from __future__ import annotations

from pathlib import Path

import pytest

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.modest_step_ratchet import (
    audit_gpu_receipt_floor,
    canonical_sha256,
    evaluate_modest_step_ratchet,
    verify_disjoint_holdout_pool,
    wilson_ci95,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "src" / "hivemind" / "jepa" / "modest_step_ratchet.py"


def test_disjoint_holdout_pool_accepts_clean_pool_and_blocks_anchor_or_spent_overlap() -> None:
    forbidden = {
        "loop1_anchors": {f"anchor-{i}" for i in range(20)},
        "spent_1334_test": {f"mbpp-{i}" for i in range(162)},
    }
    clean_ids = [f"fresh-{i:03d}" for i in range(24)]
    ok = verify_disjoint_holdout_pool(clean_ids, forbidden, min_size=20)
    assert ok["ok"] is True and ok["count"] == 24 and ok["overlaps"] == {} and ok["owner_freeze_required"] is True
    assert ok["check_sha256"] == canonical_sha256({k: v for k, v in ok.items() if k != "check_sha256"})

    leaked = verify_disjoint_holdout_pool([*clean_ids[:19], "mbpp-44", "anchor-3"], forbidden, min_size=20)
    assert leaked["ok"] is False
    assert leaked["overlaps"] == {"loop1_anchors": ["anchor-3"], "spent_1334_test": ["mbpp-44"]}

    too_small = verify_disjoint_holdout_pool(["fresh-1", "fresh-1"], forbidden, min_size=12)
    assert too_small["ok"] is False and len(too_small["reasons"]) == 2


def test_gpu_receipt_floor_auditor_catches_cpu_fallback_vram_bf16_and_self_verify() -> None:
    good_rtx = {"peak_vram_mib": 5419, "min_free_vram_mib": 2588, "bf16_used": False, "producer": "rtx2070-hivemind", "verifier": "agy-hivemind"}
    res = audit_gpu_receipt_floor(good_rtx, device_profile="rtx2070")
    assert res["ok"] is True and res["reasons"] == []

    bad = {"peak_vram_mib": 0, "min_free_vram_mib": 1200, "bf16_used": True, "producer": "agy", "verifier": "agy"}
    res_bad = audit_gpu_receipt_floor(bad, device_profile="t4")
    assert res_bad["ok"] is False and len(res_bad["reasons"]) == 4
    over = audit_gpu_receipt_floor({"peak_vram_mib": 7000, "min_free_vram_mib": 2000}, device_profile="rtx2070")
    assert over["ok"] is False and any("exceeds" in r for r in over["reasons"])

    with pytest.raises(ValueError):
        audit_gpu_receipt_floor(good_rtx, device_profile="unknown-gpu")


def test_modest_step_ratchet_keeps_real_modest_gain_and_reverts_safety_or_noise_regressions() -> None:
    lo, hi = wilson_ci95(14, 122)  # #1334 S2 false-VERIFIED: 11.48% (CI ~7.0%..18.4%)
    assert 0.065 <= lo <= 0.075 and 0.175 <= hi <= 0.190
    with pytest.raises(ValueError):
        wilson_ci95(5, 0)

    # Real modest +12% gain on 100 items with lower false-VERIFIED (6.0% <= 7.5%)
    base = [1] * 70 + [0] * 30
    cand = [1] * 82 + [0] * 18
    keep = evaluate_modest_step_ratchet(base, cand, baseline_fv_rate=0.085, candidate_fv_rate=0.060, min_modest_gain=0.03)
    assert keep["decision"] == "KEEP_AND_ADVANCE" and keep["delta"] == 0.12
    assert keep["paired_delta_ci95"][0] > 0.0 and keep["no_tier_self_promoted"] is True
    assert keep["verdict_sha256"] == canonical_sha256({k: v for k, v in keep.items() if k != "verdict_sha256"})

    # Same gain, but false-VERIFIED exceeds 7.5% ceiling or regresses vs baseline -> REVERT
    fail_fv = evaluate_modest_step_ratchet(base, cand, baseline_fv_rate=0.04, candidate_fv_rate=0.115, min_modest_gain=0.03)
    assert fail_fv["decision"] == "REVERT_FAIL_CLOSED" and len(fail_fv["reasons"]) == 2

    # Tiny +1% noise gain -> REVERT; invalid inputs raise ValueError
    noise = evaluate_modest_step_ratchet(base, [1] * 71 + [0] * 29, baseline_fv_rate=0.05, candidate_fv_rate=0.05, min_modest_gain=0.02)
    assert noise["decision"] == "REVERT_FAIL_CLOSED" and len(noise["reasons"]) >= 2
    with pytest.raises(ValueError):
        evaluate_modest_step_ratchet([], [], baseline_fv_rate=0.0, candidate_fv_rate=0.0)
    with pytest.raises(ValueError):
        evaluate_modest_step_ratchet([1], [1], baseline_fv_rate=-0.1, candidate_fv_rate=0.0)


def test_modest_step_ratchet_privacy_and_security_clean() -> None:
    scanner = PRSecurityScanner()
    for path in (MOD_PATH, Path(__file__)):
        rel, text = str(path.relative_to(ROOT)), path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []
        assert scanner.scan_python_ast_security(rel, text) == []
