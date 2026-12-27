# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for normalize_view_text in paired_view_benchmark_harness."""

from __future__ import annotations

import pytest
from hivemind.jepa.paired_view_benchmark_harness import normalize_view_text


def test_spaces_collapsed():
    """Several spaces in a row become one space."""
    assert normalize_view_text("hello   world") == "hello world"


def test_tabs_and_newlines_collapsed():
    """A tab, a newline, and a mix of them between two words also become one space."""
    assert normalize_view_text("hello\tworld") == "hello world"
    assert normalize_view_text("hello\nworld") == "hello world"
    assert normalize_view_text("hello\r\nworld") == "hello world"
    # Mixed run: spaces, tabs, and newlines between words become a single space
    assert normalize_view_text("hello \t\n \r\n world") == "hello world"


def test_trim_whitespace():
    """Whitespace at the start and at the end is removed."""
    assert normalize_view_text("  hello world  ") == "hello world"
    assert normalize_view_text("\n\t\r\nhello world\n\t\r\n") == "hello world"


def test_idempotence():
    """Normalising a canonical text changes nothing; normalising again changes nothing."""
    canonical = "hello world"
    assert normalize_view_text(canonical) == canonical
    assert normalize_view_text(normalize_view_text(canonical)) == canonical


def test_empty_string_raises():
    """An empty string raises ValueError."""
    with pytest.raises(ValueError):
        normalize_view_text("")


def test_whitespace_only_raises():
    """A string of only whitespace raises ValueError."""
    with pytest.raises(ValueError):
        normalize_view_text("   \n\t\r\n  ")


def test_non_string_raises():
    """A value that is not a string (e.g., None or 123) raises TypeError."""
    with pytest.raises(TypeError):
        normalize_view_text(None)

    with pytest.raises(TypeError):
        normalize_view_text(123)
