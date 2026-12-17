# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for the 36-task Oncology JEPA-BioLM Amendment B2 task bank and T4 queue."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import biolm_b2_task_bank as bank  # noqa: E402
from build_biolm_b2_tasks import validate_b2_payload  # noqa: E402
import train_jepa_x_biolm_b2 as trainer_b2  # noqa: E402


def test_biolm_b2_bank_full_verification() -> None:
    rep = bank.verify_bank()
    assert rep["status"] == "pass", rep["failures"]
    assert rep["total_tasks"] == 36
    assert rep["counts"] == {"train": 12, "validation": 12, "test_ext": 12}
    assert rep["ref_passed"] == 36
    assert rep["wrong_rejected"] == 36
    assert rep["stub_findings"] == []
    assert rep["contaminated_d3e0aeb"] == []
    assert rep["max_historical_difflib"] < 0.85
    assert rep["max_historical_5gram_jaccard"] < 0.85
    assert rep["max_cross_split_5gram_jaccard"] < 0.85
    assert rep["length_deconfounded_ok"] is True


def test_biolm_b2_payload_passes_amendment_b2_gate(tmp_path: Path) -> None:
    payload = bank.build_b2_payload()
    gate = validate_b2_payload(payload)
    assert gate["gate_passed"] is True
    assert gate["train"] == 12
    assert gate["validation"] == 12
    assert gate["test_ext"] == 12
    assert len({t.task_id for t in bank.BIO_B2_TASKS}) == 36

    out_json = tmp_path / "biolm_b2.json"
    out_json.write_text(json.dumps(payload), encoding="utf-8")
    assert trainer_b2.main(["--tasks-json", str(out_json), "--check-only"]) == 0


def test_biolm_b2_candidates_jsonl_and_compact_length(tmp_path: Path) -> None:
    for t in bank.BIO_B2_TASKS:
        assert len(t.reference_code) < 1200, f"Reference too long for T4 comp budget: {t.task_id}"
        assert len(t.wrong_code) < 1200, f"Wrong code too long for T4 comp budget: {t.task_id}"

    rows = bank.build_oracle_candidates(splits=("validation", "test_ext"), include_variants=False)
    assert len(rows) == 48
    assert sum(r["label"] == 1 for r in rows) == 24
    assert sum(r["label"] == 0 for r in rows) == 24
    assert len({r["cluster"] for r in rows}) == 24
    req_keys = {"id", "label", "prompt", "code", "family", "cluster", "split", "source", "oracle_variant"}
    assert all(req_keys.issubset(r.keys()) for r in rows)

    out_jsonl = tmp_path / "cands.jsonl"
    rc = bank.main(["--export-candidates-jsonl", str(out_jsonl), "--splits", "validation,test_ext"])
    assert rc == 0
    parsed = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(parsed) >= 96
    assert sum(r["label"] == 1 for r in parsed) >= 48
    assert sum(r["label"] == 0 for r in parsed) >= 40


def test_t4_biolm_b2_queue_manifest_integrity() -> None:
    q_path = REPO_ROOT / "artifacts" / "experiments" / "T4_biolm_b2_oncology_queue.json"
    q = json.loads(q_path.read_text(encoding="utf-8"))
    payload = bank.build_b2_payload()
    assert q["tasks_sha256"] == payload["tasks_sha256"]
    assert q["hardware_guardrails"]["max_gpu_budget_seconds"] <= 21600
    assert q["hardware_guardrails"]["min_free_headroom_mib"] >= 4300
    assert len(q["jobs"]) == 5
    for job in q["jobs"]:
        script_rel = job["argv"][0]
        assert (REPO_ROOT / script_rel).is_file(), f"Missing queue script: {script_rel}"
        assert "/opt/hivemind/t4" not in " ".join(job["argv"])
