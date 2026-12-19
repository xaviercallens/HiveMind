# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Pure-function tests for the clean-split SecLM CVE stage (no model, no GPU, no dataset)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("seclm_clean", ROOT / "scripts" / "train_seclm_clean_cve_dpo.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)


def test_auroc_matches_the_published_definition_and_counts_ties_half() -> None:
    assert sc.aurocs_np(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert sc.aurocs_np(np.array([1.0]), np.array([1.0])) == 0.5
    assert sc.aurocs_np(np.array([1.0, 3.0]), np.array([2.0, 2.0])) == pytest.approx(0.5)


def test_paired_delta_is_zero_for_identical_models_and_positive_for_a_better_one() -> None:
    rng = np.random.default_rng(0)
    rc = rng.normal(1.0, 1.0, 120)
    rr = rng.normal(0.0, 1.0, 120)
    same = sc.paired_delta_ci(rc, rr, rc, rr, n_boot=200)
    assert same["point"] == 0.0 and same["ci95"] == [0.0, 0.0]
    better = sc.paired_delta_ci(rc, rr, rc + 2.0, rr - 2.0, n_boot=200)
    assert better["point"] > 0.0 and better["ci95"][0] >= 0.0


def test_auroc_ci_brackets_the_point_and_reports_pair_accuracy() -> None:
    rng = np.random.default_rng(1)
    rc, rr = rng.normal(1.0, 1.0, 100), rng.normal(0.0, 1.0, 100)
    r = sc.auroc_with_ci(rc, rr, n_boot=300)
    assert r["n_pairs"] == 100 and r["ci95"][0] <= r["auroc"] <= r["ci95"][1]
    assert 0.0 <= r["pair_accuracy"] <= 1.0


def test_the_registered_constants() -> None:
    assert sc.SIM == 0.7 and sc.TARGET_CLEAN_AUROC == 0.94 and sc.GENERATION_TOLERANCE_TASKS == 1
    assert sc.PROSE_DELTA_MAX == 0.005
