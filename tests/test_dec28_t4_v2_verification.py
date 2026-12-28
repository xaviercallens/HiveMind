# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Independent V2 integrity, raw-row recomputation, and privacy tests for Dec 28 T4 receipts (#1327, #1328)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
X3R2_RECEIPT = ROOT / "artifacts" / "experiments" / "E_JEPAX3_X3R2_2026-12-28.json"
X3R2_FREEZE = ROOT / "artifacts" / "experiments" / "x3r2_2026-12-28" / "freeze.json"
S2_RECEIPT = ROOT / "artifacts" / "experiments" / "E_X4_GWAYA_E2E_DEV_S2_2026-12-28.json"
V2_DOC = ROOT / "docs" / "V2_VERIFICATION_DEC28_X3R2_AND_S2_2026-12-28.md"
LL_MD = ROOT / "LL.md"


def _canonical_seal(data: dict) -> str:
    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def test_x3r2_met_receipt_seal_and_raw_class_recomputation() -> None:
    d = json.loads(X3R2_RECEIPT.read_text(encoding="utf-8"))
    assert d["receipt_sha256"] == _canonical_seal(d)
    assert d["verdict"] == "MET"

    freeze = json.loads(X3R2_FREEZE.read_text(encoding="utf-8"))
    assert freeze["receipt_sha256"] == d["freeze_sha256"]

    arms = d["per_class"]["arms"]
    simple = d["per_class"]["simple"]
    cls_ids = sorted(arms["A"]["1"].keys())
    assert len(cls_ids) == 822

    a_mean = sum(sum(arms["A"][s][c] for s in ("1", "2", "3")) / 3.0 for c in cls_ids) / len(cls_ids)
    c_mean = sum(sum(arms["C"][s][c] for s in ("1", "2", "3")) / 3.0 for c in cls_ids) / len(cls_ids)
    j_mean = sum(sum(arms["J"][s][c] for s in ("1", "2", "3")) / 3.0 for c in cls_ids) / len(cls_ids)
    b5_mean = sum(simple[d["best_simple"]][c] for c in cls_ids) / len(cls_ids)

    assert abs(a_mean - d["r1_arms"]["A"]["mean"]) < 1e-9
    assert abs(c_mean - d["r1_arms"]["C"]["mean"]) < 1e-9
    assert abs(j_mean - d["r1_arms"]["J"]["mean"]) < 1e-9
    assert abs(b5_mean - d["r1_simple"][d["best_simple"]]["mean"]) < 1e-9
    assert (a_mean - b5_mean) >= 0.69


def test_s2_dev_receipt_seal_raw_counts_and_single_tier_diagnosis() -> None:
    d = json.loads(S2_RECEIPT.read_text(encoding="utf-8"))
    assert d["receipt_sha256"] == _canonical_seal(d)
    assert d["split"] == "dev"
    rows = d["result"]["rows"]
    assert len(rows) == 81

    counts = {}
    for arm in ("R", "S", "S2"):
        acc = sum(1 for r in rows.values() if r[arm]["accepted"])
        ok = sum(1 for r in rows.values() if r[arm]["accepted"] and r[arm]["correct"])
        bad = sum(1 for r in rows.values() if r[arm]["accepted"] and not r[arm]["correct"])
        counts[arm] = (acc, ok, bad)

    assert counts["R"] == (74, 66, 8)
    assert counts["S"] == (55, 51, 4)
    assert counts["S2"] == (71, 65, 6)

    wrong_s2 = [tid for tid, r in sorted(rows.items()) if r["S2"]["accepted"] and not r["S2"]["correct"]]
    assert wrong_s2 == ["mbpp-121", "mbpp-179", "mbpp-217", "mbpp-219", "mbpp-22", "mbpp-60"]
    # Zero new wrong answers introduced by S2 vs R
    assert all(rows[tid]["R"]["accepted"] and not rows[tid]["R"]["correct"] for tid in wrong_s2)
    # 4 of 6 surviving wrong answers came from small tiers (1.5b / 3b) agreeing with themselves
    small_tier_wrong = [tid for tid in wrong_s2 if rows[tid]["S2"]["tier"] in ("1.5b", "3b")]
    assert len(small_tier_wrong) == 4


def test_dec28_v2_report_ll_entry_and_privacy_security() -> None:
    doc_txt = V2_DOC.read_text(encoding="utf-8")
    ll_txt = LL_MD.read_text(encoding="utf-8")
    ll12f_start = ll_txt.index("## LL-2026-12f")
    ll12e_start = ll_txt.index("## LL-2026-12e")
    assert ll12f_start < ll12e_start
    assert scan_text_for_privacy_leaks(doc_txt) == []
    assert scan_text_for_privacy_leaks(ll_txt[ll12f_start:ll12e_start]) == []

    # Verify both sealed hashes are cited accurately in the V2 report
    assert json.loads(X3R2_RECEIPT.read_text(encoding="utf-8"))["receipt_sha256"] in doc_txt
    assert json.loads(S2_RECEIPT.read_text(encoding="utf-8"))["receipt_sha256"] in doc_txt

    scanner = PRSecurityScanner()
    rel = str(Path(__file__).relative_to(ROOT))
    src = Path(__file__).read_text(encoding="utf-8")
    assert scanner.scan_python_ast_security(rel, src) == []
    assert scanner.scan_text_for_secrets_and_exfiltration(src, rel) == []
    assert scanner.scan_unicode_trojan_source(src, rel) == []
