# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Pure-function tests for the JEPA-X² AUROC-oriented DPO stage (no model, no GPU, no oracle execution)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("x2dpo", ROOT / "scripts" / "train_jepa_x2_auroc_dpo.py")
x2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x2)


def _rows() -> list[dict]:
    out = []
    for t in ("a", "b"):
        for i in range(3):
            out.append({"task_id": t, "prompt": f"p_{t}", "body": f"{t}_good_{i}", "passed": True})
        for i in range(4):
            out.append({"task_id": t, "prompt": f"p_{t}", "body": f"{t}_bad_{i}", "passed": False})
    return out


def test_pairs_are_within_task_oracle_labelled_and_capped() -> None:
    pairs = x2.make_pairs(_rows(), per_task=5)
    assert len(pairs) == 10
    for pr in pairs:
        t = pr["task_id"]
        assert pr["chosen"].startswith(f"{t}_good") and pr["rejected"].startswith(f"{t}_bad") and pr["prompt"] == f"p_{t}"
    assert len({(p["chosen"], p["rejected"]) for p in pairs}) == len(pairs)


def test_pairs_are_deterministic_and_skip_tasks_without_both_classes() -> None:
    rows = _rows() + [{"task_id": "c", "prompt": "p_c", "body": "only_good", "passed": True}]
    assert x2.make_pairs(rows) == x2.make_pairs(rows)
    assert all(p["task_id"] != "c" for p in x2.make_pairs(rows))


def test_val_auroc() -> None:
    rows = [{"passed": True, "s": 2.0}, {"passed": True, "s": 3.0}, {"passed": False, "s": 1.0}, {"passed": False, "s": 2.5}]
    assert x2.val_auroc(rows, "s") == pytest.approx(0.75)


def test_task_banks_have_the_registered_splits() -> None:
    for d, n_train in (("rust_verus", 8), ("quantum", 14), ("bio", 22)):
        cfg = x2.domain_tasks(d)
        assert len(cfg["train"]) == n_train and len(cfg["val"]) >= x2.MIN_VAL_TASKS
        assert len(cfg["test"]) == 8 and len(cfg["ext"]) >= 8
        ids = {t.task_id for k in ("train", "val", "test", "ext") for t in cfg[k]}
        assert len(ids) == sum(len(cfg[k]) for k in ("train", "val", "test", "ext")), "task ids must be disjoint across splits"


def test_cache_roundtrip_and_missing_cache_is_refused(tmp_path: Path) -> None:
    for sp in x2.SPLITS:
        x2.cache_path(tmp_path, "bio", sp).write_text(json.dumps({"rows": [{"task_id": sp}]}), encoding="utf-8")
    assert set(x2.load_cache(tmp_path, "bio")) == set(x2.SPLITS)
    with pytest.raises(FileNotFoundError):
        x2.load_cache(tmp_path, "rust_verus")


def test_length_controlled_ignores_a_pure_length_signal() -> None:
    # verified bodies are always longer, and the score is just the length: pooled AUROC would be 1.0, but inside each task and
    # among length-matched pairs the score carries no information beyond length
    rows = []
    for t in "ab":
        rows.append({"task_id": t, "passed": True, "body": "x" * 100, "s": 100.0})
        rows.append({"task_id": t, "passed": False, "body": "y" * 60, "s": 60.0})
        rows.append({"task_id": t, "passed": False, "body": "z" * 95, "s": 100.0})
    lc = x2.length_controlled(rows, "s")
    assert lc["n_pairs"] == 4 and lc["within_task"] == pytest.approx(0.75)  # beats the 60-long reject, ties the 95-long one
    assert lc["n_matched_pairs"] == 2 and lc["length_matched"] == pytest.approx(0.5)  # only the 95-vs-100 pairs, a tie


def test_length_controlled_handles_tasks_without_both_classes() -> None:
    rows = [{"task_id": "a", "passed": True, "body": "x", "s": 1.0}]
    assert x2.length_controlled(rows, "s") == {"within_task": None, "n_pairs": 0, "length_matched": None, "n_matched_pairs": 0}
