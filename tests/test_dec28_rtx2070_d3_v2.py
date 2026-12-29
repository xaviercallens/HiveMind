# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Regression & integrity verification of RTX-D3 second-GPU X3R-2 replication V2 record (LL-2026-12h)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.modest_step_ratchet import audit_gpu_receipt_floor
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
V2_DOC = ROOT / "docs" / "V2_VERIFICATION_DEC28_RTX2070_D3_X3R2.md"
LL_MD = ROOT / "LL.md"

EXPECTED_CRLF_SCRIPT_DIGESTS = {
    "jepax3_g0pp.py": "fbb7b03995c27f57ecc79c72c2d0f8e3272871218128a4f90441688394ae411f",
    "jepax3_x32_trainer.py": "5c46853d4c3789e42aab94932b827fc7671abf7cd531de20139788adcc299cf4",
    "jepax3_x3r0_surface_hard.py": "b94e18c9cef74cf1411e9046de06175eb2af4ea3b6e2cb68a9557b9cc7dbf172",
    "jepax3_x3r2.py": "8d10f68f0ec3158809624e262d2d4b0ee556b3f136c9d28f6d2a65daca627d6e",
    "jepax3_x3r2_data.py": "b398fd5494d4d07e05579d2f51123b301fc908cb33279e410ef9ea417bc4ac22",
    "jepax3_x3r_trainer.py": "ef5aaee78be8849bc950379f7dc8ad0f623ea77b887d83d87af6835927e29a0c",
}


def test_rtx2070_d3_script_digests_and_gpu_floor_audit() -> None:
    for fname, expected in EXPECTED_CRLF_SCRIPT_DIGESTS.items():
        raw_lf = (ROOT / "scripts" / fname).read_bytes()
        raw_crlf = raw_lf.replace(b"\n", b"\r\n") if b"\r\n" not in raw_lf else raw_lf
        assert hashlib.sha256(raw_crlf).hexdigest() == expected

    gpu_audit = audit_gpu_receipt_floor(
        {"peak_vram_mib": 2414, "min_free_vram_mib": 5778, "bf16_used": False,
         "producer": "rtx2070-hivemind", "verifier": "agy-hivemind"},
        device_profile="rtx2070",
    )
    gpu_audit_3seed = audit_gpu_receipt_floor(
        {"peak_vram_mib": 3296, "min_free_vram_mib": 4896, "bf16_used": False,
         "producer": "rtx2070-hivemind", "verifier": "agy-hivemind"},
        device_profile="rtx2070",
    )
    assert gpu_audit["ok"] is True and gpu_audit_3seed["ok"] is True


def test_rtx2070_d3_v2_doc_ll_entry_and_security_clean() -> None:
    doc_text = V2_DOC.read_text(encoding="utf-8")
    ll_text = LL_MD.read_text(encoding="utf-8")
    assert "## LL-2026-12h" in ll_text
    for token in (
        "amcp-542588135c974639", "amcp-9ffef3b79c604069", "amcp-3e98b0b8f01d4144",
        "ef7e181ceb23f88b13b1b0fee22f51f158a591b7e3b201895747f48ce65d611a",
        "amcp-c01daad8c85c4abd", "amcp-87223c20e4e241dd",
        "e5fff66d46ecb5f3076d4989031f5a2c442bdb802619222032c75e97127fce57",
    ):
        assert token in doc_text

    scanner = PRSecurityScanner()
    for path in (V2_DOC, Path(__file__)):
        rel, text = str(path.relative_to(ROOT)), path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []
        if path.suffix == ".py":
            assert scanner.scan_python_ast_security(rel, text) == []
