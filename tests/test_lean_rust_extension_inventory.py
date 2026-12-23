"""CPU tests for the pure helpers of scripts/lean_rust_extension_inventory.py (no data files, no model)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import lean_rust_extension_inventory as inv  # noqa: E402


def test_guard_integer_form_boundary():
    assert inv.guard_pass(8, 40)  # 8000 <= 8000: exactly 20 % passes
    assert not inv.guard_pass(9, 40)
    assert inv.guard_pass(0, 0)


def test_false_accepts_at_top_pooled():
    rows = [(0.9, 1), (0.8, 0), (0.7, 1), (0.1, 0), (0.0, 0), (-1.0, 1), (-2.0, 0), (-3.0, 1), (-4.0, 0), (-5.0, 1)]
    assert inv.false_accepts_at_top(rows, 0.10) == (0, 1)
    assert inv.false_accepts_at_top(rows, 0.30) == (1, 3)


def test_top1_wrong_counts_clusters():
    by_cluster = {"a": [(1.0, 1), (0.5, 0)], "b": [(0.2, 1), (0.9, 0)], "c": [(0.0, 0), (0.0, 1)]}
    assert inv.top1_wrong(by_cluster) == 2  # b wrong; c tie -> first listed (invalid)


def test_length_auroc_orientation():
    items = [{"code": "x" * 10, "label": 1}, {"code": "x" * 5, "label": 0}]
    assert inv.auroc_longer_is_valid(items) == 1.0
    items = [{"code": "x" * 5, "label": 1}, {"code": "x" * 5, "label": 0}]
    assert inv.auroc_longer_is_valid(items) == 0.5


def test_static_lean_sites_are_counts_not_labels():
    proof = "by\n  intro h\n  simp only [add_comm, mul_one]\n  linarith [h, le_of_lt h]\n  norm_num"
    assert inv.lean_negative_sites(proof) >= 4
    assert inv.lean_positive_sites(proof) >= 2
    assert inv.lean_negative_sites("rfl") == 0
