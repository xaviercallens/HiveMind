"""CPU tests for ``scripts/build_lean_nearmiss_v1.py`` (no Lean run: the kernel call is injected)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import build_lean_nearmiss_v1 as b

SIG = "@[simp] theorem foo_add (a b : Nat) (h : a ≤ b) : a + 0 ≤ b + 1"
PROOF = "by\n  intro x\n  have hx : a ≤ b := h\n  simp only [Nat.add_zero, Nat.le_succ_of_le, hx]\n  exact Nat.le_succ_of_le hx"


def test_candidates_deterministic_and_never_original():
    c1 = b.generate_candidates(SIG, PROOF, "p1")
    c2 = b.generate_candidates(SIG, PROOF, "p1")
    assert c1 == c2 and c1
    texts = [c["proof"] for c in c1]
    assert PROOF not in texts
    assert len(set(texts)) == len(texts)
    kinds = {c["kind"] for c in c1}
    assert kinds == {"rewrite", "mutant"}
    assert sum(c["kind"] == "rewrite" for c in c1) <= b.MAX_POS
    assert sum(c["kind"] == "mutant" for c in c1) <= b.MAX_NEG
    assert [c["k"] for c in c1] == list(range(len(c1)))
    # every mutant is built on top of a rewrite (ops non-empty) and names one mutation
    assert all(c["ops"] and c["mutation"] for c in c1 if c["kind"] == "mutant")
    assert b.generate_candidates(SIG, PROOF, "p2") != c1  # seeded per pair


def test_rewrites_and_mutations_basic():
    import random

    rng = random.Random(0)
    assert "refine Nat" in b.apply_rewrite(PROOF, SIG, "exact_to_refine", 0, rng)
    renamed = b.apply_rewrite(PROOF, SIG, "rename", 0, rng)
    assert "hx" not in renamed.replace("hx_", "") or "x_" in renamed
    # signature binders are never renamed
    assert "h" in b.signature_names(SIG) and "h" not in b.hyp_names(PROOF, SIG)
    perm = b.apply_rewrite(PROOF, SIG, "simp_perm", 0, rng)
    assert perm != PROOF and sorted(perm.split("[")[1].split("]")[0].replace(" ", "").split(",")) == sorted(
        ["Nat.add_zero", "Nat.le_succ_of_le", "hx"])
    assert b.apply_mutation("by\n  norm_num [x]", "theorem t : 1 = 1", "closer_swap", 0, rng) == "by\n  linarith"
    assert b.apply_mutation("by\n  exact f 2", "theorem t : 1 = 1", "num_plus", 0, rng) == "by\n  exact f 3"
    assert "le_add" in b.apply_mutation("by\n  exact lt_add", "theorem t : 1 = 1", "name_swap", 0, rng)
    assert b.apply_mutation("by\n  a\n  b\n  c", "theorem t : 1 = 1", "delete_line", 1, rng) == "by\n  a\n  c"
    assert b._closer_of("simp only [a, b]") == "simp" and b._closer_of("simp at h") is None


def test_signature_rename_and_attributes():
    s, name = b.candidate_signature(SIG, "foo_add", 3)
    assert s.startswith("theorem foo_add_hmnm3 (a b") and name == "foo_add_hmnm3" and "@[" not in s
    s, _ = b.candidate_signature("/-- doc -/\n@[reassoc (attr := simp)]\nprivate lemma bar : True", "bar", 0)
    assert s == "private lemma bar_hmnm0 : True"
    with pytest.raises(b.Refused):
        b.candidate_signature("def bar : True", "bar", 0)


def _rec(text: str, sig: str = "theorem foo_add (a : Nat) : a = a", proof: str = "by\n  rfl") -> dict:
    a = text.index("theorem foo_add")
    return {"span": [a, len(text)], "theorem_signature": sig, "proof_term": proof, "decl_name": "foo_add"}


def test_check_text_line_map_and_truncation():
    text = "import Mathlib\n\nnamespace N\n\ntheorem foo_add (a : Nat) : a = a := by\n  rfl\n\ntheorem later : True := trivial\nend N\n"
    rec = _rec(text)
    rec["span"] = [text.index("theorem foo_add"), text.index("theorem later")]
    cands = [{"k": 0, "proof": "by\n  exact rfl"}, {"k": 1, "proof": "by\n  simp"}]
    out, lines = b.build_check_text(text, rec, cands)
    assert "theorem later" not in out  # truncated after the candidates
    ol = out.split("\n")
    for key, name in (("orig", "foo_add"), ("c0", "foo_add_hmnm0"), ("c1", "foo_add_hmnm1")):
        ln = lines[key]
        assert ol[ln["first"] - 1].startswith("theorem " + name)
        assert ol[ln["print"] - 1] == f"#print axioms {name}"
        assert ol[ln["print"] - 2] == "set_option pp.fullNames true in"
    with pytest.raises(b.Refused):
        b.build_check_text(text + "-- _hmnm\n", rec, cands)


def _msg(line: int, sev: str, data: str) -> dict:
    return {"pos": {"line": line}, "severity": sev, "data": data}


def test_judge_blocks():
    lines = {"orig": {"first": 5, "last": 6, "print": 9}, "c0": {"first": 11, "last": 12, "print": 15},
             "c1": {"first": 17, "last": 18, "print": 21}, "c2": {"first": 23, "last": 24, "print": 27},
             "c3": {"first": 29, "last": 30, "print": 33}, "c4": {"first": 35, "last": 36, "print": 39}}
    ax = "'X' depends on axioms: [propext, Classical.choice, Quot.sound]"
    msgs = [_msg(9, "information", ax), _msg(15, "information", "'X' does not depend on any axioms"),
            _msg(18, "error", "unknown identifier 'foo'"), _msg(21, "error", "unknown constant 'X'"),
            _msg(26, "error", "unexpected token 'set_option'; expected term"), _msg(27, "error", "unknown constant"),
            _msg(33, "error", "unknown constant 'c3'"),
            _msg(39, "information", "'X' depends on axioms: [sorryAx]")]
    v = b.judge_blocks(msgs, lines, returncode=1)
    assert v["orig"]["status"] == "verified" and v["c0"]["status"] == "verified"
    assert v["c1"]["status"] == "error" and v["c1"]["error_class"] == "name"
    assert v["c2"]["status"] == "error" and v["c2"]["error_class"] == "parse"
    assert v["c3"]["status"] == "print_only_error"
    assert v["c4"]["status"] == "nonstandard_axioms"
    assert all(x["status"] == "timeout" for x in b.judge_blocks(msgs, lines, returncode=None).values())
    assert b.error_class(["linarith failed to find a contradiction"]) == "semantic"
    assert b.label_of_status("verified") == 1 and b.label_of_status("error") == 0
    assert b.label_of_status("timeout") is None


def _corpus_rec(pid: str, group: str, split: str, source: str = "openai-math", proof: str = PROOF) -> dict:
    return {"pair_id": pid, "group": group, "split": split, "source": source, "proof_term": proof}


def test_selection_and_queue():
    recs = [_corpus_rec("a1", "g1", "train"), _corpus_rec("a2", "g1", "train"),
            _corpus_rec("m1", "gm", "holdout", source="mathlib@d13f23b723"),
            _corpus_rec("h1", "g2", "holdout"), _corpus_rec("s1", "g3", "eval", proof="by simp"),
            _corpus_rec("t1", "gt", "train", source="mathlib@d13f23b723")]
    sel = b.select_per_group(recs)
    assert set(sel) == {"g1", "g2", "gt"}  # Mathlib never held out; short proof ineligible; Mathlib may train
    assert sel["g1"]["pair_id"] == min(("a1", "a2"), key=lambda p: b.hkey(b.SEED, "select", p))
    q = b.queue_order(list(sel.values()))
    assert q[0]["split"] == "holdout" and {r["split"] for r in q[1:]} == {"train"}


def _write_src(tmp: Path) -> tuple[Path, dict]:
    text = "import Mathlib\n\ntheorem foo_add (a b : Nat) (h : a ≤ b) : a + 0 ≤ b + 1 := " + PROOF + "\n"
    p = tmp / "F.lean"
    p.write_text(text, encoding="utf-8")
    a = text.index("theorem foo_add")
    rec = {"group": "src:F.lean", "pair_id": "p1", "split": "holdout", "source": "openai-math",
           "env": "v4.34.1@d13f23b723", "file_path": str(p), "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
           "span": [a, len(text) - 1], "decl_name": "foo_add", "theorem_signature": SIG.replace("@[simp] ", ""),
           "proof_term": PROOF, "statement_sha256": "s1", "relpath": "F.lean"}
    return p, rec


def fake_run(check_text: str):
    """All blocks verified except candidates whose proof contains a mutated token -> semantic error."""
    out, lines = [], check_text.split("\n")
    for i, line in enumerate(lines, 1):
        if line.startswith("#print axioms"):
            name = line.split()[-1]
            k = name.rsplit("_hmnm", 1)[-1] if "_hmnm" in name else None
            # find this block's decl text
            j = i - 3
            while j > 0 and not lines[j - 1].startswith(("theorem", "private", "lemma")):
                j -= 1
            block = "\n".join(lines[j - 1:i - 3])
            bad = k is not None and int(k) % 2 == 1
            if bad:
                out.append(json.dumps({"pos": {"line": j}, "severity": "error", "data": "linarith failed"}))
            out.append(json.dumps({"pos": {"line": i}, "severity": "information",
                                   "data": f"'{name}' depends on axioms: [propext]"}))
            del block
    return 0, "\n".join(out), 1.0


def test_label_group_fake_kernel(tmp_path):
    _, rec = _write_src(tmp_path)
    row = b.label_group(rec, tmp_path / "work", timeout_s=10, run=fake_run)
    assert row["group_status"] == "ok" and row["control"]["status"] == "verified"
    labs = [c["label"] for c in row["candidates"]]
    assert labs == [1 if c["k"] % 2 == 0 else 0 for c in row["candidates"]]
    assert row["prompt"].startswith("import Mathlib") and "theorem foo_add" in row["prompt"]
    # a changed source file is refused
    Path(rec["file_path"]).write_text("changed", encoding="utf-8")
    assert b.label_group(rec, tmp_path / "work", timeout_s=10, run=fake_run)["group_status"] == "source_changed"


def test_stage_label_resume(tmp_path):
    _, rec = _write_src(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    recs = [dict(rec, group=f"g{i}", pair_id=f"p{i}") for i in range(3)]
    (out / "plan.jsonl").write_bytes(b.jsonl_bytes(recs))
    ns = argparse.Namespace(max_groups=2, deadline="2099-01-01T00:00:00+00:00", workers=1, min_mem_gb=0.0,
                            file_timeout_s=10.0, git_head="x")
    b.stage_label(out, ns, run=fake_run)
    assert [r["group"] for r in b.read_jsonl(out / "labels.jsonl")] == ["g0", "g1"]
    ns.max_groups = 0
    b.stage_label(out, ns, run=fake_run)  # resumes: only g2 is added
    assert [r["group"] for r in b.read_jsonl(out / "labels.jsonl")] == ["g0", "g1", "g2"]
    (out / "plan.jsonl").write_bytes(b.jsonl_bytes(recs[:2]))
    with pytest.raises(b.Refused):
        b.stage_label(out, ns, run=fake_run)


def _synthetic_labels(n_held: int, n_train: int, long_pos: bool = False) -> list[dict]:
    rows = []
    for split, n in (("holdout", n_held), ("train", n_train)):
        for g in range(n):
            cands = []
            for k in range(8):
                lab = k % 2
                base = 60 + (k // 2) * 3
                if long_pos and lab:
                    base += 300
                cands.append({"k": k, "proof": f"by\n  exact lemma_{split}_{g}_{k} " + "x" * base, "label": lab,
                              "status": "verified" if lab else "error", "kind": "rewrite" if lab else "mutant",
                              "ops": ["rename#0"], "mutation": None if lab else "num_plus#0",
                              "error_class": None if lab else ("name" if k == 0 else "semantic")})
            rows.append({"group": f"{split}:{g}", "pair_id": f"{split}{g}", "split": split, "source": "openai-math",
                         "group_status": "ok", "prompt": f"theorem t{split}{g} : P{g * 7919 % 104729} ∧ Q{g}",
                         "statement_sha256": f"{split}{g}", "candidates": cands})
    return rows


def test_assemble_deterministic_and_caps(tmp_path):
    for d in ("a", "b"):
        out = tmp_path / d
        out.mkdir()
        (out / "plan.jsonl").write_text("{}\n")
        (out / "labels.jsonl").write_bytes(b.jsonl_bytes(_synthetic_labels(70, 70)))
        m = b.stage_assemble(out, use_tokenizer=False)
    ma = json.loads((tmp_path / "a" / "assembled" / "manifest.json").read_text())
    assert (tmp_path / "a" / "assembled" / "manifest.json").read_bytes() == (tmp_path / "b" / "assembled" / "manifest.json").read_bytes()
    assert ma["files"] == m["files"]
    for s in ("train", "val", "heldout"):
        assert ma["splits"][s]["easy_cap_ok"]
        assert ma["splits"][s]["length_only_in_band"]
    assert all(v == 0 for v in ma["leakage_audit"].values())
    assert ma["status"] == "PASS"
    assert ma["splits"]["val"]["clusters"] >= b.VAL_MIN_CLUSTERS


def test_assemble_fails_outside_length_band(tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    (out / "plan.jsonl").write_text("{}\n")
    rows = _synthetic_labels(70, 70, long_pos=True)
    (out / "labels.jsonl").write_bytes(b.jsonl_bytes(rows))
    m = b.stage_assemble(out, use_tokenizer=False)
    # windows can not match lengths at all -> empty splits -> FAIL (never a silent pass)
    assert m["status"] == "FAIL"


def test_guard_out():
    with pytest.raises(b.Refused):
        b.guard_out(Path("/opt/hivemind/t4/x"))
    with pytest.raises(b.Refused):
        b.guard_out(b.CORPUS / "x")


def test_deadline_rejects_z(tmp_path):
    with pytest.raises(SystemExit):
        b.main(["--stage", "assemble", "--out", str(tmp_path), "--deadline", "2026-12-24T00:00:00Z"])
