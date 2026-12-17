# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Verification tests for the Tier-A Lean 4.33 Bridge Document certificate."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

import pytest

from hivemind.jepa.gwaya_lean4_hardened_gate import (
    STANDARD_LEAN4_AXIOMS,
    evaluate_gwaya_lean4_hardened_gate,
    find_lean4_binary,
    strip_lean_comments_and_strings,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_CERT = REPO_ROOT / "lean4" / "FrustrationDominanceAndPruningCert.lean"
LEAN_BIN = find_lean4_binary()


def test_frustration_dominance_cert_static_integrity() -> None:
    assert LEAN_CERT.is_file()
    raw = LEAN_CERT.read_text(encoding="utf-8")
    stripped, flaws = strip_lean_comments_and_strings(raw)
    assert flaws == []

    for forbidden in ("sorry", "admit", "native_decide", "axiom ", "unsafe ", "implemented_by"):
        assert forbidden not in stripped, f"Forbidden token {forbidden!r} found in {LEAN_CERT.name}"

    theorems = re.findall(r"(?m)^\s*theorem\s+([A-Za-z0-9_']+)", stripped)
    assert len(theorems) >= 15
    for expected in (
        "certified_pruning_zero_false_reject",
        "certified_pruning_valid_branch_survives",
        "underestimated_bound_allows_false_reject",
        "e8_cell_grouping_lipschitz_bound",
        "e8_cell_grouping_nonexpansive_invariant",
        "e8_multiplicative_coprime_2_3",
        "e8_dirichlet_mobius_exact_and_multiplicative",
        "leech_coefficients_match_eisenstein_minus_delta",
        "leech_non_multiplicative_euler_defect",
        "niemeier_never_hecke_eigenform",
        "leech_s14_prefix_term_bounds",
        "leech_dominance_certificate_s14",
        "sqrt_milli_brackets_exact",
        "leech_s13p5_prefix_term_bounds",
        "leech_dominance_certificate_s13p5",
    ):
        assert expected in theorems


@pytest.mark.skipif(LEAN_BIN is None, reason="Lean 4 binary not installed in this environment")
def test_frustration_dominance_cert_kernel_compiles_with_standard_axioms_only() -> None:
    assert LEAN_BIN is not None
    res = subprocess.run(
        [str(LEAN_BIN), str(LEAN_CERT)],
        cwd=LEAN_CERT.parent,
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert res.returncode == 0, f"Lean 4 compilation failed:\n{res.stdout}\n{res.stderr}"
    assert "sorryAx" not in res.stdout
    assert "ofReduceBool" not in res.stdout
    assert "trustCompiler" not in res.stdout

    axiom_lines = [ln for ln in res.stdout.splitlines() if "depends on axioms:" in ln]
    assert len(axiom_lines) >= 3
    for ln in axiom_lines:
        bracket = re.search(r"\[([^\]]*)\]", ln)
        assert bracket is not None
        used = {tok.strip() for tok in bracket.group(1).split(",") if tok.strip()}
        assert used <= STANDARD_LEAN4_AXIOMS, f"Non-standard axioms detected: {used - STANDARD_LEAN4_AXIOMS}"


@pytest.mark.skipif(LEAN_BIN is None, reason="Lean 4 binary not installed in this environment")
def test_niemeier_non_eigenform_verified_by_gwaya_hardened_lean4_gate() -> None:
    stmt = "theorem niemeier_never_hecke_eigenform (nRoots : Int) : 691 * nRoots ≠ 65520 := by sorry"
    code = "theorem niemeier_never_hecke_eigenform (nRoots : Int) : 691 * nRoots ≠ 65520 := by omega\n"
    verdict = evaluate_gwaya_lean4_hardened_gate(code, stmt, timeout_s=30.0)
    assert verdict.passed is True
    assert verdict.type_match == "exact"
    assert set(verdict.axioms) <= STANDARD_LEAN4_AXIOMS
    assert verdict.disallowed_axioms == ()
