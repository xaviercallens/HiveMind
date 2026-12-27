# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Integrity, SHA-256 seal, decidability, budget-cap, and privacy tests for Dec 29 SADL, INTACT & JEPA-DNA prereg."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
PREREG_JSON = ROOT / "artifacts" / "experiments" / "PREREG_E_JEPAX_SADL_INTACT_2026-12-29.json"
PREREG_MD = ROOT / "docs" / "E_JEPAX_SADL_INTACT_DEC29_PREREGISTRATION.md"
SCALE_PLAN_MD = ROOT / "JEPAXatacaleplan.md"
LAB_JOURNAL_MD = ROOT / "LL.md"


def test_dec29_preregistration_sha256_seal_and_phase_order() -> None:
    raw = json.loads(PREREG_JSON.read_text(encoding="utf-8"))
    recorded_sha = raw["config_sha256"]
    body = {k: v for k, v in raw.items() if k != "config_sha256"}
    recomputed = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    assert recorded_sha == recomputed
    assert recorded_sha in PREREG_MD.read_text(encoding="utf-8")

    # Python 3.10 datetime.fromisoformat compatibility (+00:00, never trailing Z)
    for ts_str in (
        raw["recorded_at_utc"],
        raw["scheduled_gpu_window_utc"]["start_utc"],
        raw["scheduled_gpu_window_utc"]["end_utc"],
    ):
        assert not ts_str.endswith("Z"), f"Timestamp must use +00:00 for Python 3.10 compatibility: {ts_str}"
        parsed = datetime.fromisoformat(ts_str)
        assert parsed.tzinfo is not None

    assert raw["status"] == "registered_not_run"
    assert raw["hardware_used_so_far"]["t4_gpu_used_mib"] == 0
    assert raw["scheduled_gpu_window_utc"]["target_date"] == "2026-12-29"
    assert raw["scheduled_gpu_window_utc"]["owner_go_required"] is True
    assert raw["scheduled_gpu_window_utc"]["requires_jepa_x2_gwaya_t4_validation_first"] is True
    assert raw["scheduled_gpu_window_utc"]["agora_t4_label_set_now"] is False

    # Verify strict owner phase ordering: JEPA-X2 + GWAYA first, then X3/X4
    phases = raw["phase_order"]
    assert len(phases) == 3
    assert phases[0]["phase"] == 1
    assert "JEPA-X2" in phases[0]["scope"] and "GWAYA" in phases[0]["scope"]
    assert phases[1]["phase"] == 2
    assert "JEPA-X3" in phases[1]["scope"]


def test_dec29_preregistration_hard_budget_decidable_gates_and_datasets() -> None:
    raw = json.loads(PREREG_JSON.read_text(encoding="utf-8"))
    excluded_ids = {item["id"] for item in raw["excluded_unverified_sources"]}
    assert "INTACT-Zero" in excluded_ids

    included_ids = {item["id"] for item in raw["upstream_references"]}
    assert {"SADL", "INTACT", "JEPA-DNA", "360-JEPA"}.issubset(included_ids)

    tracks_by_id = {t["track_id"]: t for t in raw["tracks"]}
    assert {"E_REACHY_INTACT_SADL_V2", "E_JEPAX4_SADL_DOMAIN_ADDON", "E17_V2_JEPA_DNA_ABLATION"} == set(
        tracks_by_id.keys()
    )

    assert len(raw["seeds"]) == 3
    assert raw["specialist_registry_invariant"] == len(JEPA_X_SPECIALIST_REGISTRY) == 11

    # Blocking #1: Hard GPU budget cap & autostop receipt fields
    guards = raw["gcp_t4_guardrails"]
    assert guards["provisioning_model"] == "SPOT"
    assert guards["static_ip_attached"] is False
    assert guards["min_free_vram_mib"] >= 4_300
    assert guards["protected_dir_forbidden"] == "/opt/hivemind/t4"
    assert not str(guards["work_dir"]).startswith("/opt/hivemind/t4")
    assert guards["require_cuda_active"] is True
    assert guards["require_autostop_armed"] is True
    assert guards["hard_stop_total_gpu_hours"] == 6.0
    assert guards["max_slots"] == 6
    assert guards["per_run_hard_cap_seconds"] == 1800
    assert guards["stop_and_report_partial_results_on_cap"] is True
    assert "vm_autostop.autostop_armed" in guards["autostop_receipt_fields_required"]
    assert guards["producer"] != guards["verifier"]
    assert "producer_harness" in guards["producer_verifier_receipt_fields_checked_by_v2"]
    assert "verifier_v2_harness" in guards["producer_verifier_receipt_fields_checked_by_v2"]

    # Blocking #2: Track 1 unified 36-episode H=8 design + B>=64 arm + structural invariant separation
    t1 = tracks_by_id["E_REACHY_INTACT_SADL_V2"]
    assert t1["evaluation_dataset"]["episodes_per_seed"] == 36
    assert t1["evaluation_dataset"]["horizon_steps"] == 8
    assert t1["evaluation_dataset"]["total_episodes"] == 108
    assert t1["evaluation_dataset"]["same_session_arm_a_baseline_required"] is True
    assert "B_large_batch_sadl_b64_gradcache" in t1["arms"]
    assert "arm_b_zero_collapse_rate" not in t1["promotion_thresholds_proposal"]

    # Blocking #3, #4, #5: Track 2 & Track 2b item-level resampling, T4-calibrated geometry gates, datasets
    t2 = tracks_by_id["E_JEPAX4_SADL_DOMAIN_ADDON"]
    assert t2["evaluation_dataset"]["no_spent_heldout_or_loop1_anchors_reopened"] is True
    assert t2["evaluation_dataset"]["resampling_unit"] == "evaluation_item_cluster"
    assert set(t2["evaluation_dataset"]["domain_splits"].keys()) == {"quantum", "security", "lean4", "biolm"}
    assert t2["promotion_thresholds_proposal"]["require_same_session_untrained_base_arm"] is True
    assert t2["promotion_thresholds_proposal"]["max_allowed_non_regression_drop_pts"] == 2.0

    t2b = tracks_by_id["E17_V2_JEPA_DNA_ABLATION"]
    assert t2b["evaluation_dataset"]["no_spent_heldout_or_loop1_anchors_reopened"] is True
    assert t2b["evaluation_dataset"]["circuit_classes_min"] >= 120
    assert t2b["promotion_thresholds_proposal"]["max_dead_dims_pct"] == 15.0
    assert t2b["promotion_thresholds_proposal"]["min_normalized_rankme"] == 0.80
    assert t2b["promotion_thresholds_proposal"]["min_rankme_contrast_vs_same_session_base"] == 10.0
    assert "min_raw_encoder_rankme_h" not in t2b["promotion_thresholds_proposal"]
    assert "protocol_invariants" in t2b


def test_dec29_preregistration_docs_and_lab_journal_cross_links_and_privacy() -> None:
    scale_txt = SCALE_PLAN_MD.read_text(encoding="utf-8")
    ll_txt = LAB_JOURNAL_MD.read_text(encoding="utf-8")
    sec12_idx = scale_txt.index("## 12. Extension Plan C")
    ll12e_start = ll_txt.index("## LL-2026-12e")
    ll12c_start = ll_txt.index("## LL-2026-12c")
    assert scan_text_for_privacy_leaks(scale_txt[sec12_idx:]) == []
    assert scan_text_for_privacy_leaks(ll_txt[ll12e_start:ll12c_start]) == []

    scanner = PRSecurityScanner()
    for path in (PREREG_JSON, PREREG_MD, Path(__file__)):
        text = path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == [], f"Privacy leak in {path.name}"
        if path.suffix == ".py":
            assert scanner.scan_python_ast_security(str(path.relative_to(ROOT)), text) == []
