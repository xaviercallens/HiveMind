# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU verification tests for JEPA-X3 X3R-3 (6-12q Clifford symplectic oracle & CWE-125 AST views)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from hivemind.jepa.honest_publication_bundle import scan_text_for_privacy_leaks
from hivemind.jepa.x3r3_structured_views import (
    GateOp,
    clifford_signature,
    generate_clifford_x3r3_family,
    generate_security_ast_sibling_pair,
    token_jaccard,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "src" / "hivemind" / "jepa" / "x3r3_structured_views.py"
PREREG_JSON = ROOT / "artifacts" / "experiments" / "PREREG_JEPA_X3_X3R3_SCALING_2026-12-28.json"
PREREG_DOC = ROOT / "docs" / "PREREG_JEPA_X3_X3R3_SCALING_2026-12-28.md"


def test_clifford_tableau_exact_algebraic_identities_up_to_12_qubits() -> None:
    n = 12
    ident = clifford_signature(n, [])
    assert clifford_signature(n, [GateOp("H", (7,)), GateOp("H", (7,))]) == ident
    assert clifford_signature(n, [GateOp("S", (3,))] * 4) == ident
    assert clifford_signature(n, [GateOp("CX", (2, 11)), GateOp("CX", (2, 11))]) == ident
    assert clifford_signature(n, [GateOp("CZ", (4, 9))]) == clifford_signature(
        n, [GateOp("H", (9,)), GateOp("CX", (4, 9)), GateOp("H", (9,))]
    )
    assert clifford_signature(n, [GateOp("H", (0,))]) != ident
    assert clifford_signature(n, [GateOp("CX", (1, 2))]) != clifford_signature(n, [GateOp("CX", (2, 1))])


@pytest.mark.parametrize("n_qubits", [6, 8, 10, 12])
def test_x3r3_clifford_families_good_views_and_hard_sibling_negatives(n_qubits: int) -> None:
    for seed in range(1, 6):
        fam = generate_clifford_x3r3_family(n_qubits=n_qubits, depth=14, seed=100 * n_qubits + seed)
        assert fam["n_qubits"] == n_qubits
        assert fam["anchor_tokens"] != fam["good_view_tokens"]
        assert fam["anchor_tokens"] != fam["sibling_neg_tokens"]
        # Hard sibling negative must stay surface-close to anchor (so B5 surface bag cannot trivially cheat)
        assert token_jaccard(fam["anchor_tokens"], fam["sibling_neg_tokens"]) >= 0.70


def test_x3r3_security_cwe125_ast_invariance_and_sibling_hardness() -> None:
    pair = generate_security_ast_sibling_pair(bound=64)
    assert pair["anchor_tokens"] == pair["good_view_tokens"]
    assert pair["anchor_tokens"] != pair["sibling_neg_tokens"]
    assert token_jaccard(pair["anchor_tokens"], pair["sibling_neg_tokens"]) >= 0.85


def test_x3r3_preregistration_seal_governance_and_security_clean() -> None:
    raw = json.loads(PREREG_JSON.read_text(encoding="utf-8"))
    rec = raw["prereg_sha256"]
    body = {k: v for k, v in raw.items() if k != "prereg_sha256"}
    assert rec == hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    assert raw["target_hardware"]["bf16_allowed"] is False
    assert raw["target_hardware"]["max_vram_mib_rtx2070"] == 6656
    assert all(raw["governance"].values())

    scanner = PRSecurityScanner()
    for path in (MOD_PATH, PREREG_JSON, PREREG_DOC, Path(__file__)):
        rel, text = str(path.relative_to(ROOT)), path.read_text(encoding="utf-8")
        assert scan_text_for_privacy_leaks(text) == [] and scanner.scan_text_for_secrets_and_exfiltration(text, rel) == []
        assert scanner.scan_unicode_trojan_source(text, rel) == []
        if path.suffix == ".py":
            assert scanner.scan_python_ast_security(rel, text) == []


def test_x3r3_export_jsonl_cli_disjoint_splits(tmp_path: Path) -> None:
    from hivemind.jepa.x3r3_structured_views import export_x3r3_jsonl, main

    for track in ("clifford", "security_ast"):
        out = tmp_path / f"{track}.jsonl"
        assert main(["--track", track, "--out", str(out), "--n-train", "6", "--n-test", "4"]) == 0
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        train_ids = {r["family_id"] for r in rows if r["split"] == "train"}
        test_ids = {r["family_id"] for r in rows if r["split"] == "test"}
        assert len(train_ids) == 6 and len(test_ids) == 4 and train_ids.isdisjoint(test_ids)
    with pytest.raises(ValueError):
        export_x3r3_jsonl(tmp_path / "bad.jsonl", "invalid_track")

