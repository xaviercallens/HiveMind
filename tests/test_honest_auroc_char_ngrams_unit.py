# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for `char_ngrams`, the near-duplicate fingerprint of the honest-AUROC contract."""

from __future__ import annotations

import pytest

from hivemind.jepa.honest_auroc import char_ngrams


@pytest.mark.parametrize("text", ["", "   ", " \t\n "])
def test_empty_or_whitespace_only_text_gives_an_empty_set(text: str) -> None:
    assert char_ngrams(text) == frozenset()


def test_text_not_longer_than_n_gives_one_element() -> None:
    assert char_ngrams("abc") == frozenset({"abc"})
    assert char_ngrams("abcde") == frozenset({"abcde"})
    assert char_ngrams("ab", n=2) == frozenset({"ab"})


def test_whitespace_runs_and_ends_are_normalised() -> None:
    clean = char_ngrams("lemma foo bar baz")
    assert char_ngrams("  lemma   foo\tbar\n\nbaz ") == clean
    assert "a b" in char_ngrams("a  \t b", n=3)


def test_case_is_ignored_and_ngrams_are_lower_case() -> None:
    grams = char_ngrams("Theorem FOO Bar")
    assert grams == char_ngrams("theorem foo bar")
    assert all(g == g.lower() for g in grams)
    assert char_ngrams("ABC") == frozenset({"abc"})


def test_number_and_length_of_ngrams_for_a_text_without_repeats() -> None:
    text = "abcdefghij"
    grams = char_ngrams(text, n=5)
    assert len(grams) == len(text) - 5 + 1
    assert all(len(g) == 5 for g in grams)
    assert char_ngrams("abcdef", n=5) == frozenset({"abcde", "bcdef"})


def test_result_is_a_frozenset_and_other_sizes_are_respected() -> None:
    grams = char_ngrams("hello", n=2)
    assert isinstance(grams, frozenset)
    assert grams == frozenset({"he", "el", "ll", "lo"})
