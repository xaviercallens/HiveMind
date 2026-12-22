# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the frozen HumanEval visible/hidden split of the GWAYA confirmation v3 (CPU only, no model, no network)."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("prep_he_v3", ROOT / "scripts/autoresearch_verify/gw_h1_h2/prepare_humaneval_v3_split.py")
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)

SPLIT_FILE = ROOT / "artifacts/experiments/GWAYA_V3_HUMANEVAL_SPLIT.json"
# Frozen in docs/E_GWH12_VERIFIER_CONFIRMATION_V3_PREREGISTRATION.md; changing the split changes these and must be a new pre-registration.
SPLIT_SHA256 = "03aececdfd3727fbed902103bcdec42e04741ebfbb2fe70d8445c64ee3f1b8eb"
IDS_SHA256 = "a3545e0cf0aed2ae4d018432bc70e3183230ba0a9c59701ad8662dba6c6bb8d9"
PARQUET_SHA256 = "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"
EXCLUDED = ["HumanEval/32", "HumanEval/34", "HumanEval/38", "HumanEval/50"]

CHECK_OK = '''
METADATA = {}

def check(candidate):
    assert True, "This prints if this assert fails 1 (good for debugging!)"
    assert candidate([1, 2]) == 3, "message with candidate in it"
    x = [4]
    assert candidate(x) == 4
    for i in range(3):
        assert candidate([i]) == i
    assert abs(candidate([0.5, 0.5]) - 1.0) < 1e-6
    assert all(candidate([k]) == k for k in range(4))
    assert math.isclose(candidate([1]), 1)
    assert candidate([]) == 0
'''


def _row(tid: str, test: str, ep: str = "f") -> dict:
    return {"task_id": tid, "prompt": f"def {ep}(xs):\n    pass\n", "test": test, "entry_point": ep}


def test_qualifying_rule_on_handwritten_check() -> None:
    s = prep.split_check(CHECK_OK, "total")
    assert not s["excluded"]
    # qualifying: [1,2]==3 ; abs(...) ; all(... for k ...) ; candidate([])==0.  Not: assert True, local x, loop body, math.*
    assert s["n_qualifying"] == 4
    assert s["n_top_level_asserts"] == 7
    assert s["visible_assert"] == "assert total([1, 2]) == 3"  # message dropped, name renamed
    assert s["hidden_asserts"] == ["assert abs(total([0.5, 0.5]) - 1.0) < 1e-6", "assert all(total([k]) == k for k in range(4))", "assert total([]) == 0"]
    for a in [s["visible_assert"], *s["hidden_asserts"]]:
        ast.parse(a)
        assert "candidate" not in a


def test_rename_is_token_level() -> None:
    src = 'candidate("candidate") == candidate_x + candidate(1)  # candidate'
    assert prep.rename_candidate(src, "g") == 'g("candidate") == candidate_x + g(1)  # candidate'


def test_prompt_setup_keeps_imports_and_helpers_not_entry_point() -> None:
    prompt = 'from typing import List\nimport math\n\nFIX = """x"""\n\ndef helper(a):\n    return a\n\ndef f(xs: List[int]):\n    """doc"""\n'
    assert prep.prompt_setup(prompt, "f") == 'from typing import List\nimport math\n\nFIX = """x"""\n\ndef helper(a):\n    return a'
    assert prep.prompt_setup("def f():\n    pass\n", "f") == ""
    assert prep.prompt_setup("from typing import List\n\ndef f(x: List[int]):\n    pass\n", "f") == "from typing import List"


def test_exclusion_under_two_qualifying() -> None:
    one = "def check(candidate):\n    assert True\n    assert candidate(1) == 1\n    for i in range(2):\n        assert candidate(i) == i\n"
    zero = "import random\n\ndef check(candidate):\n    for _ in range(5):\n        s = random.random()\n        assert candidate(s) == s\n"
    assert prep.split_check(one, "f") == {"excluded": True, "reason": "1 qualifying assert(s) < 2", "n_qualifying": 1}
    assert prep.split_check(zero, "f")["excluded"]
    assert prep.split_check("def other(candidate):\n    assert candidate(1)\n    assert candidate(2)\n", "f")["excluded"]


def test_build_split_is_deterministic_and_counts_exclusions() -> None:
    two = "def check(candidate):\n    assert candidate(1) == 1\n    assert candidate(2) == 2\n"
    rows = [_row(f"HumanEval/{i}", two) for i in range(12)] + [_row("HumanEval/12", "def check(candidate):\n    assert candidate(1) == 1\n")]
    a, b = prep.build_split(rows), prep.build_split(list(reversed(rows)))
    assert prep.canonical_bytes(a) == prep.canonical_bytes(b)
    assert (a["n_source"], a["n_included"], a["n_excluded"]) == (13, 12, 1)
    assert a["excluded"][0]["task_id"] == "HumanEval/12"
    assert sorted(p["task_id"] for p in a["problems"]) == sorted(f"HumanEval/{i}" for i in range(12))
    assert [p["task_id"] for p in a["problems"]] != [f"HumanEval/{i}" for i in range(12)]  # shuffled with the fixed seed
    assert prep.build_split(rows, seed=1)["ids_sha256"] != a["ids_sha256"]
    p = a["problems"][0]
    assert p["hidden_verdict_test"].endswith("\n\ncheck(f)\n")


def test_committed_split_file_is_frozen() -> None:
    blob = SPLIT_FILE.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == SPLIT_SHA256
    s = json.loads(blob)
    assert prep.canonical_bytes(s) == blob  # stored in canonical form
    assert (s["n_source"], s["n_included"], s["n_excluded"]) == (164, 160, 4)
    assert [e["task_id"] for e in s["excluded"]] == EXCLUDED
    assert s["ids_sha256"] == IDS_SHA256 == hashlib.sha256(json.dumps([p["task_id"] for p in s["problems"]]).encode()).hexdigest()
    assert s["source"]["parquet_sha256"] == PARQUET_SHA256
    assert len({p["task_id"] for p in s["problems"]}) == 160
    for p in s["problems"]:
        assert p["n_qualifying"] >= 2 and len(p["hidden_asserts"]) == p["n_qualifying"] - 1
        assert p["setup"] == prep.prompt_setup(p["prompt"], p["entry_point"])
        assert p["visible_assert"].startswith("assert ") and p["entry_point"] in p["visible_assert"]
    # the split rule is reproduced from the stored originals (no dataset code is executed)
    for p in s["problems"]:
        test_src = p["hidden_verdict_test"][: -len("\n\ncheck(" + p["entry_point"] + ")\n")]
        r = prep.split_check(test_src, p["entry_point"])
        assert (r["visible_assert"], r["hidden_asserts"]) == (p["visible_assert"], p["hidden_asserts"])


def test_rebuild_from_local_parquet_matches() -> None:
    try:
        path = prep.cached_parquet()
    except SystemExit:
        pytest.skip("HumanEval parquet not in the local HF cache")
    pytest.importorskip("pandas")
    split = prep.build_split(prep.load_rows(path))
    split["source"] = {"repo": prep.HE_REPO, "file": prep.HE_FILE, "snapshot": path.parent.parent.name, "parquet_sha256": prep.sha256_hex(path.read_bytes())}
    assert hashlib.sha256(prep.canonical_bytes(split)).hexdigest() == SPLIT_SHA256
