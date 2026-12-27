# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Input checks of `char_ngrams`: an n-gram size below 1 is refused instead of giving empty n-grams."""

from __future__ import annotations

import pytest

from hivemind.jepa.honest_auroc import char_ngrams


@pytest.mark.parametrize("n", [0, -1, -2])
def test_char_ngrams_refuses_a_size_below_one(n: int) -> None:
    with pytest.raises(ValueError):
        char_ngrams("abc def", n)


def test_char_ngrams_refuses_a_size_below_one_even_for_empty_text() -> None:
    with pytest.raises(ValueError):
        char_ngrams("", 0)


def test_char_ngrams_is_unchanged_for_valid_sizes() -> None:
    assert char_ngrams("Abc  DEFG") == frozenset({"abc d", "bc de", "c def", " defg"})
    assert char_ngrams("abc") == frozenset({"abc"})
    assert char_ngrams("   ") == frozenset()
    assert char_ngrams("abcd", 1) == frozenset({"a", "b", "c", "d"})
