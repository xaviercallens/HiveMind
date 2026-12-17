# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the 4-hour plain-French progress reporter and Open-Weight vs Frontier cascade logger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTER = REPO_ROOT / "scripts" / "generate_4h_jepa_x2_progress_report.py"
LOGGER = REPO_ROOT / "scripts" / "log_openweight_cascade_event.py"


def test_4h_reporter_generates_plain_french_report_and_valid_sha256(tmp_path: Path) -> None:
    md_out = tmp_path / "report.md"
    js_out = tmp_path / "status.json"
    res = subprocess.run(
        [sys.executable, str(REPORTER), "--md-out", str(md_out), "--json-out", str(js_out)],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=15.0, check=False,
    )
    assert res.returncode == 0, res.stderr
    md = md_out.read_text(encoding="utf-8")
    doc = json.loads(js_out.read_text(encoding="utf-8"))

    for heading in (
        "ce qui a bien marche",
        "Ce qui n'a pas marche",
        "Part Local / Open-Weights vs Frontier",
        "distillation pendant la periode Dream",
        "Propositions d'amelioration auto-recursives",
    ):
        assert heading in md
    assert doc["schema"] == "hivemind.jepa_x2.progress_report_4h/1"
    assert doc["metrics"]["cascade"]["instrumented_live"] is False
    assert doc["metrics"]["dream"]["status"] == "NOT_WIRED_AUTOMATICALLY"
    assert doc["metrics"]["dream"]["two_phase_policy_authorized"] is True
    assert doc["metrics"]["dream"]["phase_a_status"] == "AUTHORIZED_NOW"
    assert doc["metrics"]["gwaya_e15"]["loop_c1_minus_c0_pt"] == 7.0
    assert doc["metrics"]["alice_bob_cat_fpga_demo"]["lean4_theorem_count"] == 17
    assert doc["metrics"]["alice_bob_cat_fpga_demo"]["lean4_all_kernel_checked_zero_sorry"] is True
    r0_domains = {r["domain"] for r in doc["metrics"]["honest_auroc_receipts"]}
    assert {"rust_verus", "bio", "quantum"} <= r0_domains
    assert "AUROC honnete R0 `rust_verus`" in md
    assert len(doc["proposals"]) >= 4

    without = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    assert hashlib.sha256(json.dumps(without, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == doc["receipt_sha256"]


def test_cascade_logger_records_exports_dream_and_feeds_reporter(tmp_path: Path) -> None:
    log_path = tmp_path / "cascade.jsonl"
    dream_dir = tmp_path / "dream_out"

    # Record 2 open-weight resolutions and 1 frontier escalation (with a verified repair trace)
    r1 = subprocess.run(
        [sys.executable, str(LOGGER), "--log", str(log_path), "--record", "--task-id", "t1", "--domain", "python", "--resolved-by", "open_weight_t1"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r1.returncode == 0, r1.stderr
    r2 = subprocess.run(
        [
            sys.executable, str(LOGGER), "--log", str(log_path), "--record",
            "--task-id", "t2", "--domain", "rust_verus", "--resolved-by", "open_weight_t2",
            "--turn1-failure", "rust_borrow_or_trait_fail",
            "--prompt", "Write f", "--failed-code", "fn f() -> u64 { 0 }", "--verified-code", "fn f() -> u64 { 1 }",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r2.returncode == 0, r2.stderr
    r3 = subprocess.run(
        [sys.executable, str(LOGGER), "--log", str(log_path), "--record", "--task-id", "t3", "--domain", "lean4", "--resolved-by", "frontier", "--turn2-failure", "lean_tactic_or_type_fail"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r3.returncode == 0, r3.stderr

    r_sum = subprocess.run(
        [sys.executable, str(LOGGER), "--log", str(log_path), "--summary"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r_sum.returncode == 0, r_sum.stderr
    summary = json.loads(r_sum.stdout)
    assert summary["total"] == 3 and summary["open_weight_count"] == 2 and summary["frontier_count"] == 1

    r_exp = subprocess.run(
        [sys.executable, str(LOGGER), "--log", str(log_path), "--export-dream-dir", str(dream_dir)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r_exp.returncode == 0, r_exp.stderr
    exp_out = json.loads(r_exp.stdout)
    assert exp_out["sft_count"] == 1 and exp_out["dpo_count"] == 1 and exp_out["grpo_count"] == 1

    # Reporter picks up the live cascade log and drops the missing-telemetry proposal
    dream_log = tmp_path / "dream_runs.jsonl"
    dream_log.write_text(json.dumps({"run_id": "d1", "ratchet_passed": True}) + "\n", encoding="utf-8")
    md_out = tmp_path / "live.md"
    js_out = tmp_path / "live.json"
    rr = subprocess.run(
        [sys.executable, str(REPORTER), "--cascade-log", str(log_path), "--dream-log", str(dream_log), "--md-out", str(md_out), "--json-out", str(js_out)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert rr.returncode == 0, rr.stderr
    live_doc = json.loads(js_out.read_text(encoding="utf-8"))
    assert live_doc["metrics"]["cascade"]["instrumented_live"] is True
    assert live_doc["metrics"]["dream"]["status"] == "ACTIVE_LOGGED"
    assert not any(p["id"] == "PROP-P1-CASCADE-TELEMETRY" for p in live_doc["proposals"])

    # Negative control: missing required args fails closed
    assert subprocess.run(
        [sys.executable, str(LOGGER), "--log", str(log_path), "--record"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    ).returncode != 0


def test_reporter_and_logger_security_hygiene() -> None:
    scanner = PRSecurityScanner()
    for p in (REPORTER, LOGGER):
        txt = p.read_text(encoding="utf-8")
        assert scanner.scan_python_ast_security(str(p.relative_to(REPO_ROOT)), txt) == []
