# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Negative controls for the large Lean 4 corpus builder (synthetic repos only; no Lean, no disk 2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hivemind.jepa.lean4_large_corpus import (
    SPLITS,
    BenchmarkIndex,
    HarvestConfig,
    SourceSpec,
    axiom_scope,
    build_check_file,
    build_splits,
    classify_licence_text,
    file_imports,
    group_key,
    harvest_source,
    iter_jsonl,
    iter_theorem_spans,
    judge_pairs,
    normalize_statement,
    problem_keys_in,
)

APACHE = "                                 Apache License\n                           Version 2.0, January 2004\n"
NC = "Released for academic and research use only under CC BY-NC 4.0 with a no-training rider.\n"


def _repo(root: Path, files: dict[str, str], licence: str | None = APACHE) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if licence is not None:
        (root / "LICENSE").write_text(licence, encoding="utf-8")
    (root / "lean-toolchain").write_text("leanprover/lean4:v4.34.1\n", encoding="utf-8")
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def _harvest(tmp_path: Path, spec: SourceSpec, bench: BenchmarkIndex | None = None, seen=None):
    raw = tmp_path / "out" / f"{spec.name}.jsonl"
    files = tmp_path / "out" / f"{spec.name}.files.jsonl"
    res = harvest_source(spec, bench or BenchmarkIndex(), {} if seen is None else seen, HarvestConfig(), raw, files)
    return res, list(iter_jsonl(raw)), list(iter_jsonl(files))


GOOD = """import Mathlib

namespace Demo

theorem add_comm' (a b : ℕ) : a + b = b + a := by
  omega

/-- doc -/
@[simp] lemma two_le_three : (2 : ℕ) ≤ 3 := by
  decide

end Demo
"""


def test_good_pairs_extracted_with_spans(tmp_path: Path) -> None:
    spec = SourceSpec("demo", _repo(tmp_path / "demo", {"Demo/A.lean": GOOD}))
    res, pairs, _ = _harvest(tmp_path, spec)
    assert res["status"] == "done"
    names = [p["decl_name"] for p in pairs]
    assert names == ["add_comm'", "two_le_three"]
    text = GOOD
    for p in pairs:
        a, b = p["span"]
        assert "theorem" in text[a:b] or "lemma" in text[a:b]
        assert "end Demo" not in text[a:b]
        assert "/-- doc -/" not in text[a:b]


@pytest.mark.parametrize(
    "bad_proof",
    ["by\n  sorry", "by\n  admit", "by\n  exact sorryAx _", "by\n  native_decide", "by\n  simp\n  all_goals sorry"],
)
def test_proof_with_sorry_or_admit_is_rejected(tmp_path: Path, bad_proof: str) -> None:
    src = f"import Mathlib\n\ntheorem bad (n : ℕ) : n = n := {bad_proof}\n\ntheorem good (n : ℕ) : n + 0 = n := by\n  simp\n"
    spec = SourceSpec("demo", _repo(tmp_path / "demo", {"A.lean": src}))
    res, pairs, _ = _harvest(tmp_path, spec)
    assert [p["decl_name"] for p in pairs] == ["good"]
    assert res["stats"]["decls_seen"] == 2


def test_sorry_inside_comment_does_not_reject_but_commented_theorem_is_ignored(tmp_path: Path) -> None:
    src = (
        "import Mathlib\n\n/- theorem ghost : False := sorry -/\n\n"
        "theorem ok (n : ℕ) : n = n := by\n  -- no sorry here, just a comment\n  rfl\n"
    )
    spec = SourceSpec("demo", _repo(tmp_path / "demo", {"A.lean": src}))
    _, pairs, _ = _harvest(tmp_path, spec)
    assert [p["decl_name"] for p in pairs] == ["ok"]


def test_proof_using_repo_local_axiom_is_rejected(tmp_path: Path) -> None:
    src = (
        "import Mathlib\n\naxiom magic : ∀ n : ℕ, n = 0\n\n"
        "theorem uses_magic (n : ℕ) : n = 0 := by\n  exact magic n\n\n"
        "theorem clean (n : ℕ) : n * 1 = n := by\n  simp\n"
    )
    spec = SourceSpec("demo", _repo(tmp_path / "demo", {"A.lean": src}))
    res, pairs, _ = _harvest(tmp_path, spec)
    assert [p["decl_name"] for p in pairs] == ["clean"]
    assert res["repo_axioms"] == {".": ["magic"]}
    assert res["stats"]["reject_repo_axiom_reference"] == 1


def test_test_dir_axiom_does_not_poison_library(tmp_path: Path) -> None:
    lib = "import Mathlib\n\ntheorem lib_thm (f : ℕ → ℕ) (n : ℕ) : f n = f n := by\n  rfl\n"
    tst = "import Mathlib\n\naxiom f : ℕ → ℕ\n\ntheorem uses_f (n : ℕ) : f n = f n := by\n  rfl\n"
    spec = SourceSpec("lib", _repo(tmp_path / "lib", {"Lib/A.lean": lib, "LibTest/B.lean": tst}))
    res, pairs, _ = _harvest(tmp_path, spec)
    assert [p["decl_name"] for p in pairs] == ["lib_thm"]
    assert res["repo_axioms"] == {"LibTest": ["f"]}
    assert axiom_scope("LibTest/B.lean") == "LibTest" and axiom_scope("Lib/A.lean") == ""


def test_skip_kernel_option_file_rejected(tmp_path: Path) -> None:
    src = "import Mathlib\nset_option debug.skipKernelTC true\n\ntheorem t (n : ℕ) : n = n := by\n  rfl\n"
    spec = SourceSpec("demo", _repo(tmp_path / "demo", {"A.lean": src}))
    _, pairs, files = _harvest(tmp_path, spec)
    assert pairs == []
    assert files[0]["status"] == "skipped_skip_kernel_option"


def test_licence_unknown_or_non_permissive_skipped(tmp_path: Path) -> None:
    spec = SourceSpec("nolic", _repo(tmp_path / "nolic", {"A.lean": GOOD}, licence=None))
    _, pairs, files = _harvest(tmp_path, spec)
    assert pairs == [] and files[0]["status"] == "skipped_licence_unknown"

    root = _repo(tmp_path / "mixed", {"v1/A.lean": GOOD, "B.lean": GOOD.replace("Demo", "Other")})
    (root / "v1" / "LICENSE").write_text(NC, encoding="utf-8")
    _, pairs2, files2 = _harvest(tmp_path, SourceSpec("mixed", root))
    st = {f["relpath"]: f["status"] for f in files2}
    assert st == {"B.lean": "scanned", "v1/A.lean": "skipped_licence_non_permissive"}
    assert {p["relpath"] for p in pairs2} == {"B.lean"}
    assert classify_licence_text(NC)[1] is False
    assert classify_licence_text(APACHE) == ("Apache-2.0", True)


def test_mirror_file_is_skipped(tmp_path: Path) -> None:
    seen: dict[str, str] = {}
    a = SourceSpec("a", _repo(tmp_path / "a", {"A.lean": GOOD}), family="fam")
    b = SourceSpec("b", _repo(tmp_path / "b", {"A.lean": GOOD}), family="fam")
    _, pa, _ = _harvest(tmp_path, a, seen=seen)
    _, pb, fb = _harvest(tmp_path, b, seen=seen)
    assert len(pa) == 2 and pb == []
    assert fb[0]["status"] == "mirror" and fb[0]["mirror_of"] == "a/A.lean"


def test_benchmark_statement_is_decontaminated(tmp_path: Path) -> None:
    bench = BenchmarkIndex()
    bench_stmt = (
        "theorem mathd_algebra_478 (b h v : ℝ) (h₀ : 0 < b ∧ 0 < h ∧ 0 < v) (h₁ : v = 1 / 3 * (b * h))\n"
        "    (h₂ : b = 30) (h₃ : h = 13 / 2) : v = 65 := by sorry"
    )
    bench.add("miniF2F", "mathd_algebra_478", bench_stmt)
    # renamed, re-spaced copy (exact after normalisation) + a near copy with an extra hypothesis
    copy_exact = "theorem my_volume (b h v : ℝ)  (h₀ : 0 < b ∧ 0 < h ∧ 0 < v)\n (h₁ : v = 1 / 3 * (b * h)) (h₂ : b = 30) (h₃ : h = 13 / 2) : v = 65 := by\n  subst h₂ h₃\n  linarith [h₁]\n"
    copy_near = "theorem near (b h v : ℝ) (hx : True) (h₀ : 0 < b ∧ 0 < h ∧ 0 < v) (h₁ : v = 1 / 3 * (b * h)) (h₂ : b = 30) (h₃ : h = 13 / 2) : v = 65 := by\n  subst h₂ h₃\n  linarith [h₁]\n"
    unrelated = "theorem unrelated (x : ℝ) (h₀ : 0 < x) : 0 < x ^ 2 := by\n  positivity\n"
    src = "import Mathlib\n\n" + copy_exact + "\n" + copy_near + "\n" + unrelated
    spec = SourceSpec("demo", _repo(tmp_path / "demo", {"A.lean": src}))
    _, pairs, _ = _harvest(tmp_path, spec, bench=bench)
    m = {p["decl_name"]: p["decontam_match"] for p in pairs}
    assert m["my_volume"] == "miniF2F:mathd_algebra_478"
    assert m["near"] == "miniF2F:mathd_algebra_478"
    assert m["unrelated"] is None
    rep = build_splits([tmp_path / "out" / "demo.jsonl"], tmp_path / "corpus", HarvestConfig())
    kept = [r["decl_name"] for s in SPLITS for r in iter_jsonl(tmp_path / "corpus" / f"{s}.jsonl")]
    assert kept == ["unrelated"]
    assert rep["decontaminated_by_benchmark"] == {"miniF2F": 2}


def test_benchmark_problem_by_id_is_decontaminated(tmp_path: Path) -> None:
    bench = BenchmarkIndex()
    bench.add("miniF2F", "imo_1959_p1", "theorem imo_1959_p1 (n : ℕ) (h₀ : 0 < n) : Nat.gcd (21 * n + 4) (14 * n + 3) = 1 := by sorry")
    # a different formulation of the same problem in an Archive-style file is still dropped
    arch = "import Mathlib\n\ntheorem calculation (n k : ℕ) (h1 : k ∣ 21 * n + 4) (h2 : k ∣ 14 * n + 3) : k ∣ 1 := by\n  omega\n"
    other = "import Mathlib\n\ntheorem unrelated (n : ℕ) : n + 1 > n := by\n  omega\n"
    spec = SourceSpec("demo", _repo(tmp_path / "demo", {"Archive/Imo/Imo1959Q1.lean": arch, "Other.lean": other}))
    _harvest(tmp_path, spec, bench=bench)
    rep = build_splits([tmp_path / "out" / "demo.jsonl"], tmp_path / "corpus", HarvestConfig(), problem_keys=bench.problem_keys)
    kept = [r["decl_name"] for s in SPLITS for r in iter_jsonl(tmp_path / "corpus" / f"{s}.jsonl")]
    assert kept == ["unrelated"]
    assert rep["decontaminated_by_benchmark"] == {"miniF2F": 1}
    assert problem_keys_in("amc12a_2019_p21") == {"amc12a_2019_21"}
    assert problem_keys_in("Archive/Imo/Imo1959Q1.lean/calculation") == {"imo_1959_1"}


def test_normalize_statement_strips_name_and_comments() -> None:
    a = normalize_statement("@[simp] theorem foo (n : ℕ) -- c\n : n = n := rfl")
    b = normalize_statement("lemma   bar (n : ℕ) : n = n")
    assert a == b == "theorem _ (n : ℕ) : n = n"


def test_file_never_appears_in_two_splits(tmp_path: Path) -> None:
    files = {}
    for i in range(60):
        body = "".join(
            f"theorem t{i}_{j} (n : ℕ) : n + {i * 100 + j} = {i * 100 + j} + n := by\n  omega\n\n" for j in range(5)
        )
        files[f"M/F{i}.lean"] = "import Mathlib\n\n" + body
    # FLT-style statement/solution files must share a split group
    files["Theorems/Thm_X.lean"] = "import Mathlib\n\ntheorem x_stmt (n : ℕ) : n * 2 = 2 * n := by\n  omega\n"
    files["P2M/Sol/S_X.lean"] = "import Mathlib\n\ntheorem solution (n : ℕ) : n * 3 = 3 * n := by\n  omega\n"
    # the same statement in two files (different proofs): may not straddle splits
    for i in range(20):
        files[f"Dup/D{i}.lean"] = f"import Mathlib\n\ntheorem d{i} (n : ℕ) : n * 7 = 7 * n := by\n  {'omega' if i % 2 else 'ring'}\n"
    spec = SourceSpec("demo", _repo(tmp_path / "demo", files))
    _harvest(tmp_path, spec)
    cfg = HarvestConfig(eval_fraction=0.25, holdout_fraction=0.25)
    rep = build_splits([tmp_path / "out" / "demo.jsonl"], tmp_path / "corpus", cfg)
    where: dict[str, set[str]] = {}
    stmts: dict[str, set[str]] = {}
    for s in SPLITS:
        for r in iter_jsonl(tmp_path / "corpus" / f"{s}.jsonl"):
            where.setdefault(r["relpath"], set()).add(s)
            stmts.setdefault(r["statement_sha256"], set()).add(s)
    assert all(len(v) == 1 for v in where.values())
    assert all(len(v) == 1 for v in stmts.values())
    assert rep["file_disjoint"] and rep["statement_disjoint"]
    assert all(rep["stats"].get(f"kept_{s}", 0) > 0 for s in SPLITS)
    assert where["Theorems/Thm_X.lean"] == where["P2M/Sol/S_X.lean"]
    assert group_key("flt", "Theorems/Thm_X.lean") == group_key("flt", "P2M/Sol/S_X.lean")
    # duplicates of the same (statement, proof) are kept once
    assert rep["stats"]["dropped_duplicate_pair"] >= 1


def test_judge_pairs_requires_kernel_axiom_report() -> None:
    text = GOOD
    spans = iter_theorem_spans(text)
    from hivemind.jepa.paired_view_benchmark_harness import extract_lean4_paired_view

    pairs = []
    for i, sp in enumerate(spans):
        sig, proof = extract_lean4_paired_view(sp.text)
        pairs.append({"pair_id": f"p{i}", "span": [sp.start, sp.end], "decl_name": sp.name,
                      "theorem_signature": sig, "proof_term": proof})
    check_text, lines = build_check_file(text, pairs)
    assert check_text.count("#print axioms") == 2
    ls = check_text.splitlines()
    for ln in lines.values():
        assert ls[ln["print"] - 1].startswith("#print axioms")
        assert ls[ln["print"] - 2] == "set_option pp.fullNames true in"
        assert ("theorem" in ls[ln["first"] - 1]) or ("lemma" in ls[ln["first"] - 1])

    def msg(line: int, sev: str, data: str) -> dict:
        return {"pos": {"line": line, "column": 0}, "severity": sev, "data": data}

    p0, p1 = lines["p0"], lines["p1"]
    ok = judge_pairs(
        [msg(p0["print"], "information", "'add_comm'' depends on axioms: [propext]"),
         msg(p1["print"], "information", "'two_le_three' depends on axioms: [propext, sorryAx]")],
        lines, returncode=1,
    )
    assert ok["p0"]["status"] == "verified"
    assert ok["p1"]["status"] == "nonstandard_axioms"
    # no kernel output at all -> never verified
    none = judge_pairs([], lines, returncode=0)
    assert all(v["status"] == "no_axiom_report" for v in none.values())
    # error inside span -> not verified even with a clean axiom report
    err = judge_pairs(
        [msg(p0["first"], "error", "unsolved goals"), msg(p0["print"], "information", "'x' does not depend on any axioms")],
        lines, returncode=1,
    )
    assert err["p0"]["status"] == "error"
    assert judge_pairs([], lines, returncode=None)["p0"]["status"] == "timeout"
    # killed by a signal (e.g. OOM) after printing an early axiom report -> not verified
    killed = judge_pairs([msg(p0["print"], "information", "'x' depends on axioms: [propext]")], lines, returncode=-9)
    assert killed["p0"]["status"] == "abnormal_exit"
    sorry_warn = judge_pairs(
        [msg(p0["first"], "warning", "declaration uses 'sorry'"), msg(p0["print"], "information", "'x' depends on axioms: [sorryAx]")],
        lines, returncode=0,
    )
    assert sorry_warn["p0"]["status"] == "error"


def test_file_imports_after_copyright_and_module() -> None:
    text = "/-\nCopyright (c) 2026 X. All rights reserved.\n-/\nmodule\n\npublic import Foo.Bar\nimport Mathlib\n\n/-! doc -/\ntheorem t : True := trivial\n"
    assert file_imports(text) == ["Foo.Bar", "Mathlib"]
    assert file_imports("import Mathlib\n-- c\nimport Batteries\nopen Nat\nimport Late\n") == ["Mathlib", "Batteries"]


def test_manifest_json_serialisable(tmp_path: Path) -> None:
    spec = SourceSpec("demo", _repo(tmp_path / "demo", {"A.lean": GOOD}))
    res, _, _ = _harvest(tmp_path, spec)
    json.dumps(res)
