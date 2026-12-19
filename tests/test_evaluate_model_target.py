# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Decision-rule tests for the model-target protocol (pure Python, deterministic)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_model_target import evaluate


def _grid(value: float, seeds: int = 5, tasks: int = 12) -> list[list[float]]:
    return [[value] * tasks for _ in range(seeds)]


def test_hold_when_too_few_seeds_or_tasks() -> None:
    assert evaluate({"bar": 50, "scores": _grid(90, seeds=4)})["status"] == "HOLD"
    assert evaluate({"bar": 50, "scores": _grid(90, tasks=11)})["status"] == "HOLD"


def test_met_when_interval_clears_bar() -> None:
    r = evaluate({"bar": 70, "scores": _grid(80.0)})
    assert r["status"] == "MET" and r["ci95"] == [80.0, 80.0]


def test_not_met_when_interval_below_bar() -> None:
    assert evaluate({"bar": 80, "scores": _grid(73.0)})["status"] == "NOT_MET"


def test_uncertain_when_interval_straddles_bar() -> None:
    rows = [[(i * 7 + s * 3) % 2 * 100.0 for i in range(12)] for s in range(5)]  # noisy 0/100 tasks
    r = evaluate({"bar": 50, "scores": rows})
    assert r["status"] == "UNCERTAIN"


def test_paired_delta_must_be_positive_for_met() -> None:
    better = evaluate({"bar": 70, "scores": _grid(80.0), "baseline": _grid(75.0)})
    assert better["status"] == "MET" and better["paired_delta"] == 5.0
    same = evaluate({"bar": 70, "scores": _grid(80.0), "baseline": _grid(80.0)})
    assert same["status"] == "NOT_MET" and same["paired_delta_ci95"] == [0.0, 0.0]


def test_ragged_and_mismatched_baseline_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        evaluate({"bar": 1, "scores": [[1.0] * 12, [1.0] * 11, [1.0] * 12, [1.0] * 12, [1.0] * 12]})
    with pytest.raises(ValueError):
        evaluate({"bar": 1, "scores": _grid(1.0), "baseline": _grid(1.0, seeds=4)})


def test_receipt_is_deterministic() -> None:
    a = evaluate({"bar": 70, "scores": _grid(80.0)})
    b = evaluate({"bar": 70, "scores": _grid(80.0)})
    assert a["receipt_sha256"] == b["receipt_sha256"] and len(a["receipt_sha256"]) == 64
