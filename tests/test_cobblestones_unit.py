# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for the cobblestones_for_flops conversion function."""

import pytest

from scripts.credit_reconciliation_receipt import (
    COBBLESTONE_FLOPS_DENOM,
    COBBLESTONES_PER_GFLOP_DAY,
    cobblestones_for_flops,
)


def test_cobblestones_zero_flops():
    """Zero FLOPs must yield zero credit."""
    assert cobblestones_for_flops(0.0) == 0.0


def test_cobblestones_one_gflop_day():
    """One GFLOP-day (denominator) must yield exactly COBBLESTONES_PER_GFLOP_DAY."""
    flops = COBBLESTONE_FLOPS_DENOM
    expected = COBBLESTONES_PER_GFLOP_DAY
    assert cobblestones_for_flops(flops) == pytest.approx(expected, rel=1e-9)


def test_cobblestones_linear_twice():
    """Twice the FLOPs must yield twice the credit."""
    flops = 2.0 * COBBLESTONE_FLOPS_DENOM
    expected = 2.0 * COBBLESTONES_PER_GFLOP_DAY
    assert cobblestones_for_flops(flops) == pytest.approx(expected, rel=1e-9)


def test_cobblestones_linear_ten_times():
    """Ten times the FLOPs must yield ten times the credit."""
    flops = 10.0 * COBBLESTONE_FLOPS_DENOM
    expected = 10.0 * COBBLESTONES_PER_GFLOP_DAY
    assert cobblestones_for_flops(flops) == pytest.approx(expected, rel=1e-9)


def test_cobblestones_standard_round():
    """The standard round of 4.8e14 FLOPs must yield the expected credit."""
    flops = 4.8e14
    expected = COBBLESTONES_PER_GFLOP_DAY * (flops / COBBLESTONE_FLOPS_DENOM)
    assert cobblestones_for_flops(flops) == pytest.approx(expected, rel=1e-9)
