# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for can_co_reside input validation and basic behavior."""

import pytest

from hivemind.jepa.junior_companion_t4 import can_co_reside


def test_can_co_reside_raises_value_error_for_unknown_name():
    """Verify that an unknown model name raises ValueError with a clear message."""
    with pytest.raises(ValueError) as exc_info:
        can_co_reside(["qwen2.5-coder:3b", "nope"])

    assert "nope" in str(exc_info.value)
    assert "Unknown model name(s)" in str(exc_info.value)


def test_can_co_reside_returns_true_for_known_names():
    """Verify that known model names return True when they fit."""
    result = can_co_reside(["qwen2.5-coder:3b"])
    assert result is True


def test_can_co_reside_handles_empty_list():
    """Verify that an empty list returns True with default limits."""
    assert can_co_reside([]) is True


def test_can_co_reside_raises_value_error_for_multiple_unknown_names():
    """Verify that multiple unknown names are all listed in the error message."""
    with pytest.raises(ValueError) as exc_info:
        can_co_reside(["unknown1", "unknown2", "qwen2.5-coder:3b"])

    assert "unknown1" in str(exc_info.value)
    assert "unknown2" in str(exc_info.value)
