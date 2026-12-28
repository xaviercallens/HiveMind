# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU smoke, fail-closed, receipt-seal, and security tests for scripts/jepax3_x3r3_train.py."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "scripts" / "jepax3_x3r3_train.py"


def _write_synthetic_triples(path: Path) -> None:
    rows = []
    for i in range(16):
        split = "train" if i < 10 else "test"
        g1, g2, g3 = f"H({i % 6})", f"CX({i % 6},{(i + 1) % 6})", f"S({(i + 2) % 6})"
        rows.append({
            "family_id": f"fam-{i}",
            "split": split,
            "anchor_tokens": [g1, g2, g3],
            "good_view_tokens": [g2, g1, g3, "H(0)", "H(0)"],
            "sibling_neg_tokens": [g1, g2, f"H({(i + 2) % 6})"],
        })
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_x3r3_trainer_cpu_smoke_receipt_seal_and_no_overwrite(tmp_path: Path) -> None:
    data = tmp_path / "triples.jsonl"
    receipt = tmp_path / "x3r3_smoke_receipt.json"
    _write_synthetic_triples(data)

    proc = subprocess.run(
        [sys.executable, str(TRAINER), "--data-jsonl", str(data), "--receipt", str(receipt),
         "--device", "cpu", "--steps", "4", "--batch-size", "4", "--seeds", "1"],
        check=False, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sealed = rec["receipt_sha256"]
    body = {k: v for k, v in rec.items() if k != "receipt_sha256"}
    assert sealed == hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    assert rec["evidence"] is False and rec["no_tier_self_promoted"] is True
    assert rec["gpu"]["bf16_used"] is False
    assert set(rec["arms"]) == {"A", "J", "C"}
    assert "delta_A_vs_B5" in rec and "delta_A_vs_J" in rec

    # Refuses to overwrite existing receipt
    again = subprocess.run(
        [sys.executable, str(TRAINER), "--data-jsonl", str(data), "--receipt", str(receipt), "--device", "cpu"],
        check=False, capture_output=True, text=True,
    )
    assert again.returncode != 0


def test_x3r3_trainer_refuses_silent_cpu_fallback_when_cuda_requested(tmp_path: Path) -> None:
    import torch

    if torch.cuda.is_available():
        pytest.skip("Host has CUDA; CPU-only fail-closed check not applicable")
    data = tmp_path / "triples.jsonl"
    _write_synthetic_triples(data)
    proc = subprocess.run(
        [sys.executable, str(TRAINER), "--data-jsonl", str(data), "--receipt", str(tmp_path / "r.json"), "--device", "cuda:0"],
        check=False, capture_output=True, text=True,
    )
    assert proc.returncode != 0 and "fail closed" in proc.stderr.lower()


def test_x3r3_trainer_privacy_and_security_clean() -> None:
    scanner = PRSecurityScanner()
    for path in (TRAINER, Path(__file__)):
        rel, text = str(path.relative_to(ROOT)), path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []
        assert scanner.scan_python_ast_security(rel, text) == []
