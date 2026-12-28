# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Independent V2 regression & diagnostic verification of HiveMind PR #1334 (162-problem test split)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from hivemind.jepa.autoresearch_verify import canonical_sha256
from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
TEST_RECEIPT = ROOT / "artifacts" / "experiments" / "E_X4_GWAYA_E2E_TEST_S2_2026-12-28.json"
V2_DOC = ROOT / "docs" / "V2_VERIFICATION_DEC28_1334_AND_RTX2070_PASS1.md"
LL_MD = ROOT / "LL.md"

EXPECTED_FILE_SHA256 = "4750ffb322960b54090df0f5a2cf8a3da44aa640455d49ad2a578c2dd75f6577"
EXPECTED_RECEIPT_SHA256 = "b2f6ee1698edfe996d6c044366dfff22f4fd05eabecc1df76993fc9d86c2931c"
EXPECTED_CONFIG_SHA256 = "81397aec28203bb4d57abce78d729f1825cc8eec5aa167f44d58a35376e406f1"


def test_1334_test_split_cryptographic_seals_and_exact_metrics() -> None:
    raw_bytes = TEST_RECEIPT.read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == EXPECTED_FILE_SHA256

    data = json.loads(raw_bytes.decode("utf-8"))
    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    assert data["receipt_sha256"] == EXPECTED_RECEIPT_SHA256 == canonical_sha256(body)
    assert data["config_sha256"] == EXPECTED_CONFIG_SHA256 == canonical_sha256(data["config"])
    assert (data["mode"], data["split"], data["n_ids"], data["dirty"]) == ("t4-real", "test", 162, False)

    rows = data["result"]["rows"]
    assert len(rows) == 162
    expected_counts = {"R": (149, 118, 31), "S": (102, 90, 12), "S2": (122, 108, 14)}
    for arm, (exp_acc, exp_ok, exp_wrong) in expected_counts.items():
        acc = [k for k, v in rows.items() if v[arm]["accepted"]]
        ok = [k for k in acc if rows[k][arm]["correct"]]
        wrong = [k for k in acc if not rows[k][arm]["correct"]]
        assert (len(acc), len(ok), len(wrong)) == (exp_acc, exp_ok, exp_wrong)
        rep = data["result"]["code"][arm]
        assert (rep["accepted"], rep["accepted_correct"], rep["false_verified"]) == (exp_acc, exp_ok, exp_wrong)

    assert data["result"]["decision"]["S"]["verdict"] == "FAIL"
    assert data["result"]["decision"]["S2"]["verdict"] == "FAIL"
    assert data["result"]["decision"]["S2"]["replaces_S"] is False


def test_1334_s2_all_14_errors_are_small_tier_self_agreement_and_7b_is_zero() -> None:
    data = json.loads(TEST_RECEIPT.read_text(encoding="utf-8"))
    rows = data["result"]["rows"]

    tier_acc: Counter[str] = Counter()
    tier_wrong: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for row in rows.values():
        s2 = row["S2"]
        if not s2["accepted"]:
            continue
        tier_acc[s2["tier"]] += 1
        if not s2["correct"]:
            tier_wrong[s2["tier"]] += 1
            steps = s2.get("steps") or []
            reason = steps[-1].get("a_reason") if steps else row["S"].get("a_reason")
            reasons[reason] += 1

    assert (tier_wrong["1.5b"], tier_acc["1.5b"]) == (11, 85)
    assert (tier_wrong["3b"], tier_acc["3b"]) == (3, 23)
    assert (tier_wrong["7b"], tier_acc["7b"]) == (0, 14)
    assert reasons == Counter({"candidates agree": 14})


def test_v2_docs_ll_entry_and_security_clean() -> None:
    doc_text = V2_DOC.read_text(encoding="utf-8")
    ll_text = LL_MD.read_text(encoding="utf-8")
    assert "## LL-2026-12g" in ll_text
    assert EXPECTED_FILE_SHA256 in doc_text
    assert "amcp-f6075357a7cc454c" in doc_text and "amcp-9e6f478d866b4bf6" in doc_text

    scanner = PRSecurityScanner()
    for path in (V2_DOC, Path(__file__)):
        rel, text = str(path.relative_to(ROOT)), path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []
        if path.suffix == ".py":
            assert scanner.scan_python_ast_security(rel, text) == []
