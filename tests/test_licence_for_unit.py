# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for licence_for in lean4_large_corpus."""

from __future__ import annotations

from hivemind.jepa.lean4_large_corpus import licence_for


def test_licence_for_file_own_directory():
    """A file whose own directory has an entry gets that entry."""
    lic_map = {"src": ("MIT", True, "LICENSE.MIT")}
    result = licence_for("src/main.py", lic_map)
    assert result == ("MIT", True, "LICENSE.MIT")


def test_licence_for_file_two_levels_below_nearest_entry():
    """A file two directory levels below the nearest entry gets that entry."""
    # File path: 'a/b/c/d/e.py' -> parent 'd' (no entry) -> parent 'c' (no entry) -> parent 'b' (has entry).
    # We need to walk up from 'd', then 'c', then find 'b'. So nearest entry is at 'b'.
    # File path relative: "a/b/c/d/e.py"
    # Parent 1: "a/b/c/d"
    # Parent 2: "a/b/c"
    # Parent 3: "a/b" (has entry) -> Stop.
    lic_map = {"a/b": ("Apache-2.0", False, "LICENSE.APACHE")}
    result = licence_for("a/b/c/d/e.py", lic_map)
    assert result == ("Apache-2.0", False, "LICENSE.APACHE")


def test_licence_for_directory_vs_root_precedence():
    """When both a directory and the root have an entry, a file below that directory gets the directory's entry."""
    # File path: 'src/lib/main.py'
    # Parent 1: 'src/lib' (has entry) -> Stop. Root is never checked because we found one.
    lic_map = {"src/lib": ("MIT", True, "LICENSE.MIT"), "": ("BSD-3-Clause", True, "LICENSE.BSD")}
    result = licence_for("src/lib/main.py", lic_map)
    assert result == ("MIT", True, "LICENSE.MIT")


def test_licence_for_file_elsewhere_gets_root_entry():
    """A file elsewhere (not under the specific directory entry) gets the root's entry."""
    # File path: 'docs/readme.md'
    # Parent 1: 'docs' (no entry) -> Parent 2: '' (root, has entry).
    lic_map = {"src": ("MIT", True, "LICENSE.MIT"), "": ("BSD-3-Clause", True, "LICENSE.BSD")}
    result = licence_for("docs/readme.md", lic_map)
    assert result == ("BSD-3-Clause", True, "LICENSE.BSD")


def test_licence_for_file_at_top_level_gets_root_entry():
    """A file at the top level of the repository gets the root entry when there is one."""
    # File path: 'readme.md' -> Parent 1: '' (root).
    lic_map = {"": ("BSD-3-Clause", True, "LICENSE.BSD")}
    result = licence_for("readme.md", lic_map)
    assert result == ("BSD-3-Clause", True, "LICENSE.BSD")


def test_licence_for_sibling_directory_excluded():
    """An entry of a sibling directory is not used."""
    # File path: 'src/lib/main.py'
    # Parent 1: 'src/lib' (no entry) -> Parent 2: 'src' (has entry).
    # Sibling 'docs' has an entry, but we are in 'src'.
    lic_map = {"src": ("MIT", True, "LICENSE.MIT"), "docs": ("BSD-3-Clause", True, "LICENSE.BSD")}
    result = licence_for("src/lib/main.py", lic_map)
    assert result == ("MIT", True, "LICENSE.MIT")


def test_licence_for_empty_map():
    """With an empty map, the result is (None, False, '')."""
    result = licence_for("src/main.py", {})
    assert result == (None, False, "")


def test_licence_for_no_entry_on_way_up():
    """With a map that has no entry on the way up, the result is (None, False, '')."""
    # File path: 'a/b/c/d/e.py' -> walk up until root. No entries in map.
    lic_map = {"other": ("MIT", True, "LICENSE.MIT")}
    result = licence_for("a/b/c/d/e.py", lic_map)
    assert result == (None, False, "")


def test_licence_for_root_only_entry():
    """With only a root entry, files at any level get that entry."""
    lic_map = {"": ("GPL-3.0", True, "LICENSE.GPL")}
    result = licence_for("a/b/c/file.py", lic_map)
    assert result == ("GPL-3.0", True, "LICENSE.GPL")


def test_licence_for_root_only_entry_top_level():
    """With only a root entry, top-level files get that entry."""
    lic_map = {"": ("GPL-3.0", True, "LICENSE.GPL")}
    result = licence_for("file.py", lic_map)
    assert result == ("GPL-3.0", True, "LICENSE.GPL")
