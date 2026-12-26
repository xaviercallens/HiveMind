# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for `assign_group_split`, the hash-based train/eval/holdout split of file groups."""

from __future__ import annotations

from hivemind.jepa.lean4_large_corpus import assign_group_split

KEYS = [f"family:file_{i}.lean" for i in range(2000)]


def _split(key: str, ev: float, ho: float, seed: int = 7) -> str:
    return assign_group_split(key, eval_fraction=ev, holdout_fraction=ho, seed=seed)


def test_same_key_and_seed_give_the_same_split() -> None:
    first = [_split(k, 0.2, 0.1) for k in KEYS[:200]]
    assert first == [_split(k, 0.2, 0.1) for k in KEYS[:200]]
    assert set(first) <= {"train", "eval", "holdout"}


def test_both_fractions_zero_give_train() -> None:
    assert {_split(k, 0.0, 0.0) for k in KEYS[:300]} == {"train"}


def test_holdout_fraction_one_gives_holdout() -> None:
    assert {_split(k, 0.0, 1.0) for k in KEYS[:300]} == {"holdout"}


def test_eval_fraction_one_gives_eval() -> None:
    assert {_split(k, 1.0, 0.0) for k in KEYS[:300]} == {"eval"}


def test_shares_are_close_to_the_fractions() -> None:
    got = [_split(k, 0.2, 0.1) for k in KEYS]
    assert abs(got.count("eval") / len(KEYS) - 0.2) < 0.04
    assert abs(got.count("holdout") / len(KEYS) - 0.1) < 0.04
    assert abs(got.count("train") / len(KEYS) - 0.7) < 0.04


def test_another_seed_moves_some_keys() -> None:
    a = [_split(k, 0.2, 0.1, seed=1) for k in KEYS]
    b = [_split(k, 0.2, 0.1, seed=2) for k in KEYS]
    assert a != b
