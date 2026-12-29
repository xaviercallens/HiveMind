# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""End-to-end & no-socket tests for RTX 2070 pure-inference MoE producer validation."""

from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "rtx2070_moe_inference_e2e.py"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import rtx2070_moe_inference_e2e as runner_mod


def _loopback_up() -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            with socket.create_connection(("127.0.0.1", int(srv.getsockname()[1])), timeout=0.5):
                return True
    except OSError:
        return False


def test_rtx2070_fleet_probe_no_sockets_pass_and_offline() -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/v1/hivemind/producers/fleet":
            return httpx.Response(200, json={
                "object": "hivemind.producer_fleet", "live_hiveminders": 1, "distinct_physical_gpus": 1,
                "live_models": ["granite-moe", "coder", "coder-lite", "crowd-v1"],
                "hiveminders": [{"handle": "rtx2070-moe-producer", "status": "live", "live_endpoints": 1,
                                 "models": ["granite-moe", "coder", "coder-lite", "crowd-v1"]}],
            })
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as cli:
        ok_rec = runner_mod.probe_fleet(gateway_url="https://gw.test", handle="rtx2070-moe-producer", client=cli)
        miss_rec = runner_mod.probe_fleet(gateway_url="https://gw.test", handle="rtx2070-missing", client=cli)
    assert ok_rec["all_checks_ok"] is True and ok_rec["checks"]["rtx2070_handle_live"] is True
    assert miss_rec["all_checks_ok"] is False and miss_rec["checks"]["rtx2070_handle_live"] is False


def test_rtx2070_pure_inference_moe_producer_end_to_end_real_stack(tmp_path: Path) -> None:
    if not _loopback_up():
        pytest.skip("loopback 127.0.0.1 is down in isolated network namespace")
    receipt_path = tmp_path / "rtx2070_moe_e2e_receipt.json"
    proc = subprocess.run([sys.executable, str(RUNNER), "--mode", "mock", "--receipt", str(receipt_path)],
                          check=False, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    body = {k: v for k, v in rec.items() if k != "receipt_sha256"}
    assert rec["receipt_sha256"] == hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    assert rec["pure_inference_only"] is True and rec["evidence"] is False and rec["all_checks_ok"] is True
    assert rec["checks"] == {
        "fleet_registered_8192": True, "shield_auth_401": True, "oversized_moe_blocked_403": True,
        "context_overflow_400_refused": True, "granite_moe_e2e_200": True, "granite_moe_stream_sse_200": True,
        "moe_alias_rust_kernel_e2e_200": True, "crowd_v1_corouted_e2e_200": True, "hmt_ledger_exact_and_chained": True,
    }
    assert rec["oversized_moe_http_codes"] == {"gpt-oss:20b": 403, "qwen3-coder:30b": 403}
    assert rec["fleet_context_tokens"]["granite-moe"] == 8192
    assert rec["hmt_balances"]["producer"] > 10.0 and rec["hmt_balances"]["consumer"] < 100.0
    assert subprocess.run([sys.executable, str(RUNNER), "--mode", "mock", "--receipt", str(receipt_path)], check=False, capture_output=True).returncode != 0


def test_rtx2070_moe_e2e_privacy_and_security_clean() -> None:
    scanner = PRSecurityScanner()
    for path in (RUNNER, Path(__file__)):
        rel, text = str(path.relative_to(ROOT)), path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []
        assert scanner.scan_python_ast_security(rel, text) == []
