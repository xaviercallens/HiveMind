# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests for scripts/build_jepa_x2_candidates_v3.py: determinism, zero overlaps, length neutrality, no leakage.

Run: CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_jepax2_candidates_v3.py --noconftest -q
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_jepa_x2_candidates_v3 as v3

RULE = {"heldout_target": 14, "val_min": 3, "val_target_pos": 8, "train_floor": 5}
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _word(rng: random.Random, n: int = 7) -> str:
    return "".join(rng.choice(LETTERS) for _ in range(n))


def _code(fn: str, var: str, c1: int, c2: int, extra: int, rng: random.Random) -> str:
    terms = "".join(f" + {rng.randint(10, 99)}" for _ in range(extra))
    return f"def {fn}(x):\n    {var} = x * {c1} - {c2}{terms}\n    return {var}\n"


def _cluster(cid: str, rng: random.Random, *, with_prompt: bool, oracle: str = "exec_harness") -> list[dict]:
    """One task: 5 positives around length L, 3 near-miss negatives around L, 4 much shorter negatives.

    Unbalanced, the pooled length-only AUROC is high ("longer is valid"); a length-neutral build must remove that.
    """
    fn, var = f"fn_{_word(rng)}", _word(rng, 5)
    prompt = f"Task {_word(rng, 9)} {_word(rng, 11)}: implement {fn} {_word(rng, 8)} {_word(rng, 10)}."
    base = rng.randint(3, 6)
    rows = []
    for i in range(5):
        rows.append({"code": _code(fn, var, 7 + i, 3, base + (i % 2), rng), "label": 1, "kind": "reference" if i == 0 else "reflow"})
    for i in range(3):
        rows.append({"code": _code(fn, var, 50 + i, 4, base + (i % 2), rng), "label": 0, "kind": "mutant"})
    for i in range(4):
        rows.append({"code": f"def {fn}(x):\n    return x * {80 + i}\n", "label": 0, "kind": "wrong" if i == 0 else "mutant"})
    out = []
    for n, r in enumerate(rows):
        row = {"task_id": cid, "cluster": cid, "kind": r["kind"], "oracle": oracle}
        if with_prompt:
            row.update({"id": f"{cid}::{n:02d}", "prompt": prompt, "code": r["code"], "body": r["code"], "label": r["label"],
                        "source": "synthetic"})
        else:
            row.update({"prompt": prompt, "body": r["code"], "passed": bool(r["label"])})
        out.append(row)
    return out


def _write_inputs(root: Path, *, n_v2: int = 22, n_w2: int = 10, extra_v2: list[dict] | None = None) -> tuple[Path, Path]:
    rng = random.Random(20261222)
    v2_dir, ho_dir = root / "candidates_v2", root / "wave2_heldout_candidates"
    v2_dir.mkdir(parents=True)
    ho_dir.mkdir(parents=True)
    v2_rows = []
    for i in range(n_v2):
        v2_rows += _cluster(f"q_train_{i:02d}", rng, with_prompt=True, oracle="pinned_io_differential" if i < 2 else "exec_harness")
    v2_rows += extra_v2 or []
    w2_rows = []
    for i in range(n_w2):
        w2_rows += _cluster(f"q_test_{i:02d}", rng, with_prompt=False)
    (v2_dir / "quantum_train_candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in v2_rows), encoding="utf-8")
    (ho_dir / "quantum.json").write_text(json.dumps({"rows": w2_rows}), encoding="utf-8")
    return v2_dir, ho_dir


def _build(root: Path, out_name: str = "candidates_v3", **kw) -> dict:
    v2_dir, ho_dir = _write_inputs(root, **kw) if not (root / "candidates_v2").exists() else (root / "candidates_v2",
                                                                                              root / "wave2_heldout_candidates")
    return v3.build(root / out_name, v2_dir=v2_dir, heldout_dir=ho_dir, domains=["quantum"], **RULE)


def _rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def test_determinism_same_sha_twice(tmp_path: Path) -> None:
    a = _build(tmp_path, "out_a")
    b = _build(tmp_path, "out_b")
    fa, fb = a["domains"]["quantum"]["files"], b["domains"]["quantum"]["files"]
    assert fa == fb and len(fa) == 4
    for name in fa:
        assert (tmp_path / "out_a" / name).read_bytes() == (tmp_path / "out_b" / name).read_bytes()
        assert v3.file_sha256(tmp_path / "out_a" / name) == fa[name]


def test_zero_overlaps_and_trainer_reproduces_val(tmp_path: Path) -> None:
    m = _build(tmp_path)
    sec = m["domains"]["quantum"]
    assert set(sec["overlaps"].values()) == {0}
    out = tmp_path / "candidates_v3"
    tr, va = _rows(out / "quantum_train_candidates.jsonl"), _rows(out / "quantum_val_candidates.jsonl")
    ho = _rows(out / "quantum_heldout_candidates.json")
    for a, b in ((tr, va), (tr, ho), (va, ho)):
        assert not {r["cluster"] for r in a} & {r["cluster"] for r in b}
        assert not {r["code"] for r in a} & {r["code"] for r in b}
        assert not {r["prompt"] for r in a} & {r["prompt"] for r in b}
    # every wave-2 cluster is held out; pinned-I/O clusters never are
    assert {r["cluster"] for r in ho} >= {f"q_test_{i:02d}" for i in range(10)}
    assert not {r["cluster"] for r in ho} & {"q_train_00", "q_train_01"}
    assert sec["splits"]["heldout"]["mixed_clusters"] == RULE["heldout_target"]
    # the trainer's own split of the trainval file gives exactly the val file (checked again here, independently)
    from hivemind.jepa.nearmiss_dpo_objective import (
        build_within_cluster_preference_pairs,
        split_clusters_disjoint,
    )

    rep = sec["trainer_reproduction"]
    pairs, _ = build_within_cluster_preference_pairs(_rows(out / rep["file"]), max_pairs_per_cluster=16, language="python")
    _, vp, _ = split_clusters_disjoint(pairs, val_fraction=rep["val_fraction"], min_val_clusters=rep["min_val_clusters"],
                                       seed=rep["split_seed"])
    assert {p.cluster for p in vp} == {r["cluster"] for r in va}
    # every kept train / val candidate is used by some trainer pair (k <= 4 per class, 16-pair cap)
    for name in ("train", "inner_val"):
        s = sec["splits"][name]
        assert s["trainer_pairs"]["unique_items_in_pairs"] == s["items"]
        assert s["trainer_pairs"]["length_matched_10pct"] == s["trainer_pairs"]["pairs"]


def test_length_only_auroc_within_bounds_on_confounded_input(tmp_path: Path) -> None:
    import train_jepa_x2_nearmiss_dpo_t4 as trainer

    from hivemind.jepa import heldout_adapter_gate as gate

    v2_dir, ho_dir = _write_inputs(tmp_path)
    raw = gate.heldout_items(v3.load_pool("quantum", v2_dir, ho_dir))
    before = trainer.length_only_auroc(raw)
    assert before["auroc"] > 0.70 and before["direction"] == "longer_is_valid"  # the confound is really there
    m = v3.build(tmp_path / "candidates_v3", v2_dir=v2_dir, heldout_dir=ho_dir, domains=["quantum"], **RULE)
    splits = m["domains"]["quantum"]["splits"]
    for name, s in splits.items():
        assert 0.40 <= s["length_only_auroc"] <= 0.60, (name, s["length_only_auroc"])
        assert s["positives"] == s["negatives"]
    assert m["domains"]["quantum"]["criterion_length_only_in_band_every_split"] is True
    assert m["domains"]["quantum"]["no_sign_flip_train_heldout"] is True
    assert m["rule"]["auroc_band"] == [0.40, 0.60]


def test_band_and_sign_flip_rule() -> None:
    assert v3.AUROC_BAND == (0.40, 0.60)
    assert v3.no_sign_flip(0.53, 0.58) and v3.no_sign_flip(0.47, 0.44) and v3.no_sign_flip(0.5, 0.62)
    assert not v3.no_sign_flip(0.466, 0.629)  # the v3 Quantum case: train "shorter", held-out "longer"


def test_refresh_manifest_never_changes_data(tmp_path: Path) -> None:
    m1 = _build(tmp_path)
    out = tmp_path / "candidates_v3"
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.name != "manifest.json"}
    v2_dir, ho_dir = tmp_path / "candidates_v2", tmp_path / "wave2_heldout_candidates"
    m2 = v3.build(out, v2_dir=v2_dir, heldout_dir=ho_dir, domains=["quantum"], refresh_manifest=True, **RULE)
    assert m2["domains"]["quantum"]["files"] == m1["domains"]["quantum"]["files"]
    assert before == {p.name: p.read_bytes() for p in out.iterdir() if p.name != "manifest.json"}
    (out / "quantum_train_candidates.jsonl").write_bytes(b"tampered\n")
    with pytest.raises(v3.Refused, match="differs"):
        v3.build(out, v2_dir=v2_dir, heldout_dir=ho_dir, domains=["quantum"], refresh_manifest=True, **RULE)


def test_choose_window_keeps_every_pair_within_ten_percent() -> None:
    mk = lambda i, n, lab: {"id": f"c::{lab}{i}", "code": "x" * n, "label": lab}
    pos = [mk(i, n, 1) for i, n in enumerate((100, 104, 108, 150, 160))]
    neg = [mk(i, n, 0) for i, n in enumerate((40, 101, 106, 109, 155))]
    ps, ns, _ = v3.choose_window(pos, neg, 4, 0.0)
    assert len(ps) == len(ns) == 3
    lengths = [len(r["code"]) for r in ps + ns]
    assert min(lengths) >= 0.9 * max(lengths)
    assert v3.choose_window([mk(0, 100, 1)], [mk(0, 10, 0)], 4, 0.0)[0] == []


def test_no_heldout_item_reachable_from_train(tmp_path: Path) -> None:
    # a v2 task that is a renamed copy of a wave-2 task (same function name and code) must land on the held-out side
    rng = random.Random(7)
    v2_dir, ho_dir = _write_inputs(tmp_path)
    w2 = [r for r in json.loads((ho_dir / "quantum.json").read_text())["rows"] if r["task_id"] == "q_test_03"]
    smuggled = [{"id": f"q_train_smuggled::{n:02d}", "task_id": "q_train_smuggled", "cluster": "q_train_smuggled",
                 "prompt": f"Rephrased {_word(rng, 12)} {_word(rng, 12)}", "code": r["body"] + "\n", "body": r["body"] + "\n",
                 "label": int(r["passed"]), "kind": r["kind"], "oracle": "exec_harness", "source": "synthetic"} for n, r in enumerate(w2)]
    with (v2_dir / "quantum_train_candidates.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in smuggled))
    m = v3.build(tmp_path / "candidates_v3", v2_dir=v2_dir, heldout_dir=ho_dir, domains=["quantum"], **RULE)
    sec = m["domains"]["quantum"]
    assert ["q_test_03", "q_train_smuggled"] in sec["pool"]["link_groups_multi"]
    out = tmp_path / "candidates_v3"
    held = {r["cluster"] for r in _rows(out / "quantum_heldout_candidates.json")}
    trainside = _rows(out / "quantum_train_candidates.jsonl") + _rows(out / "quantum_val_candidates.jsonl")
    assert "q_train_smuggled" in held and "q_train_smuggled" not in {r["cluster"] for r in trainside}
    links = v3.cluster_links(trainside + _rows(out / "quantum_heldout_candidates.json"))
    assert not [link for link in links if (link[0] in held) != (link[1] in held)]


def test_audit_refuses_a_heldout_row_copied_into_train(tmp_path: Path) -> None:
    _build(tmp_path)
    out = tmp_path / "candidates_v3"
    tr, va = _rows(out / "quantum_train_candidates.jsonl"), _rows(out / "quantum_val_candidates.jsonl")
    ho = _rows(out / "quantum_heldout_candidates.json")
    copied = dict(ho[0], cluster="q_train_new_id", task_id="q_train_new_id", prompt="a brand new prompt text")
    with pytest.raises(v3.Refused, match="leakage"):
        v3.audit_splits(tr + [copied], va, ho)


def test_refuses_overwrite_and_protected_paths(tmp_path: Path) -> None:
    _build(tmp_path)
    with pytest.raises(v3.Refused, match="frozen"):
        _build(tmp_path)
    with pytest.raises(v3.Refused, match="protected"):
        v3.guard_out(Path("/opt/hivemind/t4/candidates_v3"))
    with pytest.raises(v3.Refused, match="input directory"):
        v3.guard_out(tmp_path / "candidates_v2")


def test_rust_verus_is_excluded_with_a_reason(tmp_path: Path) -> None:
    m = _build(tmp_path)
    assert m["domains"]["rust_verus"]["status"] == "EXCLUDED"
    assert "wave-2" in m["domains"]["rust_verus"]["reason"]


FROZEN = v3.DEFAULT_OUT_DIR
COMMITTED = v3.DEFAULT_MANIFEST


@pytest.mark.skipif(not (FROZEN / "manifest.json").is_file() or not COMMITTED.is_file(), reason="frozen v3 data not on this host")
def test_frozen_files_match_committed_manifest() -> None:
    committed = json.loads(COMMITTED.read_text(encoding="utf-8"))
    for sec in committed["domains"].values():
        if sec["status"] != "BUILT":
            continue
        for name, sha in sec["files"].items():
            assert v3.file_sha256(FROZEN / name) == sha, name
        assert set(sec["overlaps"].values()) == {0}
        assert sec["criterion_length_only_in_band_every_split"] is True
        assert sec["no_sign_flip_train_heldout"] is True
    assert committed["rule"]["auroc_band"] == [0.40, 0.60]
