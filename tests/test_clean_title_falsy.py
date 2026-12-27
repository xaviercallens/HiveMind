# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for clean_title handling of falsy values."""

from hivemind.swarm.amcp_github import clean_title


def test_clean_title_preserves_falsy_values() -> None:
    assert clean_title(0) == "0"
    assert clean_title(0.0) == "0.0"
    assert clean_title(False) == "False"


def test_clean_title_none_and_empty_string() -> None:
    assert clean_title(None) == ""
    assert clean_title("") == ""
