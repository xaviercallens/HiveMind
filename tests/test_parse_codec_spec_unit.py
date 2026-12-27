# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for parse_codec_spec."""

import pytest

from scripts.e13_swarm_lib import parse_codec_spec


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("none", (None, 0.0, False)),
        ("E8@2+EF", ("E8", 2.0, True)),
        ("Z@1.5", ("Z", 1.5, False)),
    ],
)
def test_parse_codec_spec_valid(spec: str, expected: tuple):
    assert parse_codec_spec(spec) == expected


@pytest.mark.parametrize(
    "spec",
    [
        "E8",
        "Q@2",
        "E8@2+XX",
    ],
)
def test_parse_codec_spec_invalid(spec: str):
    with pytest.raises(ValueError, match="bad codec spec"):
        parse_codec_spec(spec)
