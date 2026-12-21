# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests for scripts/build_jepa_x2_candidates_v2.py: held-out leak detection (negative controls), length tools."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_jepa_x2_candidates_v2 as v2  # noqa: E402
import jepa_x2_pinned_io_tasks as pin  # noqa: E402
from build_jepa_x2_oracle_candidates import py_rename_locals  # noqa: E402


@pytest.fixture()
def bio_index(tmp_path: Path) -> v2.HeldoutIndex:
    """A held-out file built like wave2_heldout_candidates/bio.json from the real bank evaluation tasks."""
    _, evals = v2.load_hivemind_bank_tasks("bio")
    rows = [{"task_id": t.task_id, "kind": "reference", "body": t.reference_code, "passed": True} for t in evals]
    rows += [{"task_id": t.task_id, "kind": "wrong_body", "body": t.wrong_code, "passed": False} for t in evals]
    (tmp_path / "bio.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")
    return v2.build_heldout_index("bio", tmp_path)


def _as_source(t, *, task_id: str | None = None, ref: str | None = None) -> v2.SourceTask:
    return v2.SourceTask(task_id or t.task_id, "bio", t.prompt, ref or t.reference_code, t.wrong_code, t.test_harness,
                         "test", "exec_harness")


def test_heldout_index_matches_bank_and_file(bio_index: v2.HeldoutIndex) -> None:
    _, evals = v2.load_hivemind_bank_tasks("bio")
    assert {t.task_id for t in evals} <= bio_index.cluster_ids
    assert len(bio_index.candidate_bodies) == 2 * len(evals)


def test_heldout_file_with_unknown_cluster_is_refused(tmp_path: Path) -> None:
    (tmp_path / "bio.json").write_text(json.dumps({"rows": [{"task_id": "not_a_bank_task", "body": "x"}]}), encoding="utf-8")
    with pytest.raises(RuntimeError):
        v2.build_heldout_index("bio", tmp_path)


def test_negative_control_heldout_task_with_its_own_id_is_detected(bio_index: v2.HeldoutIndex) -> None:
    _, evals = v2.load_hivemind_bank_tasks("bio")
    leak = _as_source(evals[0])
    assert any("task_id is held out" in r for r in bio_index.task_leaks(leak))


def test_negative_control_renamed_heldout_task_is_detected(bio_index: v2.HeldoutIndex) -> None:
    """A held-out cluster smuggled into train under a new id with renamed locals must still be caught."""
    _, evals = v2.load_hivemind_bank_tasks("bio")
    caught = 0
    for t in evals:
        leak = _as_source(t, task_id=f"train_copy_{t.task_id}", ref=py_rename_locals(t.reference_code))
        reasons = bio_index.task_leaks(leak)
        assert reasons, t.task_id
        caught += 1
    assert caught == len(evals)


def test_negative_control_heldout_body_in_candidate_rows_is_detected(bio_index: v2.HeldoutIndex) -> None:
    _, evals = v2.load_hivemind_bank_tasks("bio")
    t = evals[3]
    clean_rows = [{"id": "c::p00", "cluster": "biob2_train_cpm_normalize", "code": "def f(x):\n    return x + 1\n"}]
    assert v2.audit_rows(clean_rows, bio_index) == []
    leaked = clean_rows + [{"id": "c::n00", "cluster": "brand_new_cluster", "code": t.reference_code}]
    leaks = v2.audit_rows(leaked, bio_index)
    assert [x["id"] for x in leaks] == ["c::n00"]
    assert v2.audit_rows([{"id": "x", "cluster": t.task_id, "code": "pass"}], bio_index)  # held-out cluster id alone


def test_clean_train_tasks_are_not_flagged(bio_index: v2.HeldoutIndex) -> None:
    train, _ = v2.load_hivemind_bank_tasks("bio")
    flagged = [t.task_id for t in train if bio_index.task_leaks(t)]
    assert len(flagged) <= 3, flagged  # a few r0 train tasks are near copies of r0 test tasks and are dropped on purpose
    assert "biob2_train_cpm_normalize" not in flagged


def test_same_length_rename_preserves_length_and_behaviour(tmp_path: Path) -> None:
    src = "def f(xs):\n    total = 0\n    for v in xs:\n        total += v * v\n    return total\n"
    out = v2.same_length_rename(src)
    import ast

    assert len(ast.unparse(ast.parse(src))) == len(out) and out != ast.unparse(ast.parse(src))
    for i, code in enumerate((src, out)):
        p = tmp_path / f"f{i}.py"
        p.write_text(code + "\nassert f([1, 2, 3]) == 14\n", encoding="utf-8")
        assert subprocess.run([sys.executable, "-I", str(p)], capture_output=True, timeout=30).returncode == 0


def test_select_length_balanced_caps_and_orders() -> None:
    pos = [{"kind": k, "len_chars": n} for k, n in (("reference", 100), ("localrename", 130), ("reflow", 95))]
    neg = [{"kind": f"mutant-{i}", "len_chars": 60 + 5 * i} for i in range(30)]
    p, n = v2.select_length_balanced(pos, neg)
    assert len(p) == 3 and len(n) == v2.MAX_NEG_PER_CLUSTER
    anchor = p[0]["len_chars"]
    gaps = [abs(r["len_chars"] - anchor) for r in n]
    assert gaps == sorted(gaps)


def test_trainer_pairs_never_cross_clusters_and_length_auroc_is_oriented() -> None:
    rows = []
    for c in ("a", "b"):
        rows += [{"cluster": c, "code": f"def {c}(x):\n    return x + 1\n", "label": 1, "source": "s", "oracle": "o", "language": "python"},
                 {"cluster": c, "code": f"def {c}(x):\n    return x - 1\n", "label": 0, "source": "s", "oracle": "o", "language": "python"}]
    m = v2.domain_metrics(rows, "bio")
    assert m["trainer_pairs"] == 2 and m["clusters_with_both_labels"] == 2
    assert m["chosen_longer_rate"] == 0.0 and m["chosen_equal_length_rate"] == 1.0
    assert m["length_only_auroc_oriented"] == 0.5
    assert v2.oriented_length_auroc([{"code": "xx", "label": 0}, {"code": "x", "label": 1}]) == 1.0


def test_pinned_io_task_oracle_accepts_reference_and_rejects_mutant(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text(
        "import math\n\n\ndef gc_skew(seq: str) -> float:\n    \"\"\"(G - C) / (G + C) of a DNA string, 0 when neither occurs.\"\"\"\n"
        "    g = seq.count('G')\n    c = seq.count('C')\n    if g + c == 0:\n        return 0.0\n    return (g - c) / (g + c)\n",
        encoding="utf-8",
    )
    fns = pin.extract_pure_functions(tmp_path)
    assert [f["name"] for f in fns] == ["gc_skew"]
    task = pin.pin_task(fns[0], sys.executable)
    assert task is not None and task["n_cases"] >= pin.MIN_CASES

    def run(code: str) -> bool:
        p = tmp_path / "check.py"
        p.write_text(code + "\n" + task["test_harness"], encoding="utf-8")
        return subprocess.run([sys.executable, "-I", str(p)], capture_output=True, timeout=30).returncode == 0

    assert run(task["reference_code"])
    assert not run(task["reference_code"].replace("(g - c)", "(c - g)"))


def test_impure_functions_are_not_mined(tmp_path: Path) -> None:
    (tmp_path / "m.py").write_text(
        "import os\nLIMIT = 3\n\n\ndef uses_global(x: int) -> int:\n    \"\"\"doc\"\"\"\n    y = x + LIMIT\n    return y\n\n\n"
        "def uses_os(x: str) -> str:\n    \"\"\"doc\"\"\"\n    y = os.path.join(x, 'a')\n    return y\n",
        encoding="utf-8",
    )
    assert pin.extract_pure_functions(tmp_path) == []


def test_mined_task_from_heldout_provenance_or_spec_is_detected(bio_index: v2.HeldoutIndex) -> None:
    def mined(origin: str) -> v2.SourceTask:
        return v2.SourceTask("pin_bio_x", "bio", "Write `fresh_fn(a: float) -> float`: new.", "def fresh_fn(a):\n    return a\n",
                             "def fresh_fn(a):\n    return -a\n", "", "pinned:test", "pinned_io_differential", origin=origin)

    assert "sim/crc_rnaseq_crossplatform_stroma.py" in bio_index.source_files
    assert bio_index.task_leaks(mined("sim/crc_rnaseq_crossplatform_stroma.py::anything"))
    assert bio_index.task_leaks(mined("sim/score_pearson_delta.py::pool"))
    assert bio_index.task_leaks(mined("sim/unrelated_module.py::fresh_fn")) == []
