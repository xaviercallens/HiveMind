# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""End-to-end tests for RTX 2070 pure-inference MoE producer integration (real Gateway + Shield + Agent)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "rtx2070_moe_inference_e2e.py"


def test_rtx2070_pure_inference_moe_producer_end_to_end_real_stack(tmp_path: Path) -> None:
    receipt_path = tmp_path / "rtx2070_moe_e2e_receipt.json"
    proc = subprocess.run(
        [sys.executable, str(RUNNER), "--mode", "mock", "--receipt", str(receipt_path)],
        check=False, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    rec = json.loads(receipt_path.read_text(encoding="utf-8"))

    sealed = rec["receipt_sha256"]
    body = {k: v for k, v in rec.items() if k != "receipt_sha256"}
    assert sealed == hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()

    assert rec["pure_inference_only"] is True
    assert rec["evidence"] is False
    assert rec["all_checks_ok"] is True
    assert rec["checks"] == {
        "fleet_registered_8192": True,
        "shield_auth_401": True,
        "oversized_moe_blocked_403": True,
        "granite_moe_e2e_200": True,
        "moe_alias_rust_kernel_e2e_200": True,
        "crowd_v1_corouted_e2e_200": True,
        "hmt_ledger_exact_and_chained": True,
    }
    assert rec["oversized_moe_http_codes"] == {"gpt-oss:20b": 403, "qwen3-coder:30b": 403}
    assert rec["fleet_context_tokens"]["granite-moe"] == 8192
    assert rec["fleet_context_tokens"]["coder"] == 8192
    assert rec["fleet_context_tokens"]["crowd-v1"] == 8192
    assert rec["hmt_balances"]["producer"] > 10.0 and rec["hmt_balances"]["consumer"] < 100.0

    # Refuses to overwrite existing sealed receipt
    again = subprocess.run([sys.executable, str(RUNNER), "--mode", "mock", "--receipt", str(receipt_path)], check=False, capture_output=True, text=True)
    assert again.returncode != 0


def test_rtx2070_moe_e2e_privacy_and_security_clean() -> None:
    scanner = PRSecurityScanner()
    for path in (RUNNER, Path(__file__)):
        rel, text = str(path.relative_to(ROOT)), path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []
        assert scanner.scan_python_ast_security(rel, text) == []
