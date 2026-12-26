# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for `size_shortfalls`, the size gate of the held-out adapter evaluation."""

from __future__ import annotations

from hivemind.jepa.heldout_adapter_gate import (
    DEFAULT_MIN_PAIRS,
    DEFAULT_MIN_PER_CLASS,
    MIN_CLUSTERS,
    size_shortfalls,
)

PER_CLASS = DEFAULT_MIN_PER_CLASS
ENOUGH = max(DEFAULT_MIN_PAIRS, 2 * DEFAULT_MIN_PER_CLASS)


def test_thresholds_are_consistent_with_this_file() -> None:
    assert 2 * PER_CLASS >= DEFAULT_MIN_PAIRS


def test_exactly_at_the_three_thresholds_nothing_is_reported() -> None:
    assert size_shortfalls(PER_CLASS, PER_CLASS, MIN_CLUSTERS) == []


def test_one_cluster_short_gives_one_message_about_clusters() -> None:
    out = size_shortfalls(PER_CLASS, PER_CLASS, MIN_CLUSTERS - 1)
    assert len(out) == 1
    assert "clusters" in out[0]
    assert str(MIN_CLUSTERS - 1) in out[0] and str(MIN_CLUSTERS) in out[0]


def test_small_class_with_enough_items_gives_one_message_about_classes() -> None:
    out = size_shortfalls(ENOUGH, PER_CLASS - 1, MIN_CLUSTERS)
    assert len(out) == 1
    assert "per-class" in out[0]
    assert str(PER_CLASS - 1) in out[0] and str(PER_CLASS) in out[0]


def test_one_item_short_in_one_class_gives_total_then_classes() -> None:
    out = size_shortfalls(PER_CLASS, PER_CLASS - 1, MIN_CLUSTERS)
    assert len(out) == 2
    assert out[0].startswith("N=") and str(DEFAULT_MIN_PAIRS) in out[0]
    assert "per-class" in out[1]


def test_everything_too_small_gives_three_messages_in_order() -> None:
    out = size_shortfalls(1, 0, 0)
    assert len(out) == 3
    assert "clusters" in out[0]
    assert out[1].startswith("N=1 ")
    assert "per-class" in out[2] and "1/0" in out[2]
