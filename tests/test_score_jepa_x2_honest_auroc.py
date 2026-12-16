# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Pure-function tests for the JEPA-X² honest-AUROC scorer (no model, no GPU, no Verus)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("score_x2", ROOT / "scripts" / "score_jepa_x2_honest_auroc.py")
sx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sx)


def test_mutants_are_single_distinct_edits() -> None:
    body = "{\n    if a >= b { a + 1 } else { b }\n}"
    ms = sx.mutants(body, limit=10)
    assert ms and len(ms) == len(set(ms)) and body not in ms
    assert "{\n    if a > b { a + 1 } else { b }\n}" in ms
    assert all(sum(x != y for x, y in zip(m, body)) <= 3 or len(m) != len(body) for m in ms)
    assert len(sx.mutants(body, limit=2)) == 2


def test_semantics_preserving_transforms() -> None:
    body = "{\n    let ab = if a >= b { a } else { b };\n    if ab >= c { ab } else { c }\n}"
    assert sx.reflow(body) == "{ let ab = if a >= b { a } else { b }; if ab >= c { ab } else { c } }"
    r = sx.rename_locals(body)
    assert "let ab_r = if a >= b" in r and "if ab_r >= c { ab_r }" in r  # parameters a, b, c untouched
    assert sx.rename_locals("{ a + b }") == "{ a + b }"


def test_auroc_basic() -> None:
    assert sx.auroc([3.0, 4.0], [1.0, 2.0]) == 1.0
    assert sx.auroc([1.0], [1.0]) == 0.5
    import math

    assert math.isnan(sx.auroc([], [1.0]))


def test_cluster_bootstrap_ci_and_paired_delta() -> None:
    rows = []
    for t in range(6):
        for k in range(4):
            passed = k < 2
            rows.append({"task_id": f"t{t}", "passed": passed, "base": float(k % 3), "ckpt": (10.0 if passed else 0.0) + k * 0.01})
    res = sx.cluster_bootstrap(rows, ["base", "ckpt"], n_boot=300)
    assert res["n_tasks"] == 6 and res["n_boot_used"] > 0
    assert res["ckpt"]["auroc"] == 1.0 and res["ckpt"]["ci95"][0] == 1.0
    assert res["delta"]["point"] == pytest.approx(1.0 - res["base"]["auroc"], abs=1e-4)
    lo, hi = res["base"]["ci95"]
    assert 0.0 <= lo <= res["base"]["auroc"] <= hi <= 1.0
