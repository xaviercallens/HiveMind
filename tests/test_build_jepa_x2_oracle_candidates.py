# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Pure-function tests for the JEPA-X² honest-AUROC scorer (no model, no GPU, no Verus)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_x2", ROOT / "scripts" / "build_jepa_x2_oracle_candidates.py")
sx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sx)


def test_mutants_are_single_distinct_edits() -> None:
    body = "{\n    if a >= b { a + 1 } else { b }\n}"
    ms = sx.mutants(body, limit=10)
    assert ms and len(ms) == len(set(ms)) and body not in ms
    assert "{\n    if a > b { a + 1 } else { b }\n}" in ms
    assert all(sum(x != y for x, y in zip(m, body)) <= 3 or len(m) != len(body) for m in ms)
    assert len(sx.mutants(body, limit=2)) == 2


def test_semantics_preserving_transforms() -> None:
    body = "{\n    let ab = if a >= b { a } else { b };\n    if ab >= c { ab } else { c }\n}"
    assert sx.reflow(body) == "{ let ab = if a >= b { a } else { b }; if ab >= c { ab } else { c } }"
    r = sx.rename_locals(body)
    assert "let ab_r = if a >= b" in r and "if ab_r >= c { ab_r }" in r  # parameters a, b, c untouched
    assert sx.rename_locals("{ a + b }") == "{ a + b }"


def test_auroc_basic() -> None:
    assert sx.auroc([3.0, 4.0], [1.0, 2.0]) == 1.0
    assert sx.auroc([1.0], [1.0]) == 0.5
    import math

    assert math.isnan(sx.auroc([], [1.0]))


def test_cluster_bootstrap_ci_and_paired_delta() -> None:
    rows = []
    for t in range(6):
        for k in range(4):
            passed = k < 2
            rows.append({"task_id": f"t{t}", "passed": passed, "base": float(k % 3), "ckpt": (10.0 if passed else 0.0) + k * 0.01})
    res = sx.cluster_bootstrap(rows, ["base", "ckpt"], n_boot=300)
    assert res["n_tasks"] == 6 and res["n_boot_used"] > 0
    assert res["ckpt"]["auroc"] == 1.0 and res["ckpt"]["ci95"][0] == 1.0
    assert res["delta"]["point"] == pytest.approx(1.0 - res["base"]["auroc"], abs=1e-4)
    lo, hi = res["base"]["ci95"]
    assert 0.0 <= lo <= res["base"]["auroc"] <= hi <= 1.0


def _load_source(tmp_path: Path, name: str, source: str):
    """Import ``source`` as a module from a temporary file (no dynamic exec of strings)."""
    f = tmp_path / f"{name}.py"
    f.write_text(source, encoding="utf-8")
    s = importlib.util.spec_from_file_location(name, f)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


def test_python_semantics_preserving_transforms_keep_parameters(tmp_path: Path) -> None:
    code = "def gc(seq, k=2):\n    total = 0\n    for ch in seq:  # count\n        total += ch in 'GC'\n    return total / len(seq)\n"
    re_ = sx.py_reformat(code)
    assert "# count" not in re_ and "def gc(seq, k=2):" in re_
    rn = sx.py_rename_locals(code)
    assert "def gc(seq, k=2):" in rn and "total_r" in rn and "ch_r" in rn and "seq_r" not in rn
    assert _load_source(tmp_path, "orig_gc", code).gc("GATC") == _load_source(tmp_path, "renamed_gc", rn).gc("GATC") == 0.5


def test_globals_and_nonlocals_are_not_renamed() -> None:
    code = "def f(x):\n    global G\n    G = x\n    y = G + 1\n    return y\n"
    rn = sx.py_rename_locals(code)
    assert "G = x" in rn and "y_r = G + 1" in rn


def test_py_wrap_return_and_bank_selection(tmp_path: Path) -> None:
    code = "def sq(x):\n    return x * x + 1\n"
    wrapped = sx.py_wrap_return(code, var_name="_out")
    assert "_out = x * x + 1" in wrapped and "return _out" in wrapped
    assert _load_source(tmp_path, "sq_orig", code).sq(5) == _load_source(tmp_path, "sq_wrap", wrapped).sq(5) == 26
    unchanged = "def id_fn(x):\n    return x\n"
    assert sx.py_wrap_return(unchanged) == unchanged

    with pytest.raises(ValueError, match="Unsupported bank"):
        sx._select_bank_tasks((), (), bank="unknown")


def test_b2_rust_quantum_and_bio_candidates_meet_power_requirement() -> None:
    # Rust/Verus B2 (label=False on CI without Verus binary): 12 test clusters, 24 with val
    rust_test = sx.build_rust_candidates(bank="b2", label=False)
    rust_all = sx.build_rust_candidates(bank="b2", label=False, include_val=True)
    assert len({r["task_id"] for r in rust_test}) == 12
    assert len({r["task_id"] for r in rust_all}) == 24
    assert all(r["max_train_jaccard"] < sx.DEDUP_JACCARD for r in rust_all)

    # Pure-NumPy Quantum B2 + pure-stdlib BioLM B2 Oncology: real CPU oracle labelling
    q_rows = sx.build_quantum_candidates(bank="b2", label=True)
    assert len({r["task_id"] for r in q_rows}) == 12
    assert sum(r["passed"] for r in q_rows) >= sx.MIN_PER_CLASS
    assert sum(not r["passed"] for r in q_rows) >= sx.MIN_PER_CLASS

    b_rows = sx.build_bio_candidates(bank="b2", label=True)
    assert len({r["task_id"] for r in b_rows}) == 12
    assert sum(r["passed"] for r in b_rows) >= sx.MIN_PER_CLASS
    assert sum(not r["passed"] for r in b_rows) >= sx.MIN_PER_CLASS


def test_committed_b2_candidate_artifacts_and_security_hygiene() -> None:
    import hashlib
    import json
    from hivemind.security.pr_security_scanner import PRSecurityScanner

    for rel, expected_domain in (
        ("artifacts/experiments/E_JEPAX2_QUANTUM_B2_CANDIDATES_2026-12-18.json", "quantum"),
        ("artifacts/experiments/E_JEPAX2_BIO_B2_ONCOLOGY_CANDIDATES_2026-12-18.json", "bio"),
    ):
        doc = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        assert doc["schema"] == "hivemind.jepa_x2.honest_auroc/1"
        assert doc["domain"] == expected_domain
        assert doc["bank"] == "b2"
        assert doc["n_requirement_met"] is True
        assert doc["candidates"]["n_clusters"] == 12
        assert doc["candidates"]["oracle_pass"] >= sx.MIN_PER_CLASS
        assert doc["candidates"]["oracle_fail"] >= sx.MIN_PER_CLASS
        rows = doc["rows"]
        recomputed = hashlib.sha256(
            json.dumps([[r["task_id"], r["body"], r["passed"]] for r in rows]).encode()
        ).hexdigest()
        assert doc["candidate_set_sha256"] == recomputed

    script_p = ROOT / "scripts" / "build_jepa_x2_oracle_candidates.py"
    src = script_p.read_text(encoding="utf-8")
    scanner = PRSecurityScanner()
    assert scanner.scan_python_ast_security("scripts/build_jepa_x2_oracle_candidates.py", src) == []
