# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Input checks of `assign_group_split`: fractions outside [0, 1] or summing above 1 are refused."""

from __future__ import annotations

import pytest

from hivemind.jepa.lean4_large_corpus import assign_group_split


@pytest.mark.parametrize("ev, ho", [(0.8, 0.8), (-0.5, 0.2), (0.2, -0.1), (1.5, 0.0), (0.0, 1.01)])
def test_invalid_fractions_are_refused(ev: float, ho: float) -> None:
    with pytest.raises(ValueError):
        assign_group_split("family:File.lean", eval_fraction=ev, holdout_fraction=ho, seed=1)


def test_valid_fractions_still_split_every_key() -> None:
    keys = [f"family:file_{i}.lean" for i in range(300)]
    got = [assign_group_split(k, eval_fraction=0.25, holdout_fraction=0.25, seed=3) for k in keys]
    assert set(got) == {"train", "eval", "holdout"}
    assert got == [assign_group_split(k, eval_fraction=0.25, holdout_fraction=0.25, seed=3) for k in keys]


def test_limit_fractions_are_accepted() -> None:
    assert assign_group_split("k", eval_fraction=0.0, holdout_fraction=0.0, seed=1) == "train"
    assert assign_group_split("k", eval_fraction=1.0, holdout_fraction=0.0, seed=1) == "eval"
    assert assign_group_split("k", eval_fraction=0.0, holdout_fraction=1.0, seed=1) == "holdout"
    assert assign_group_split("k", eval_fraction=0.5, holdout_fraction=0.5, seed=1) in {"eval", "holdout"}
