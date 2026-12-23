# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests for the Lean / Rust part-B DPO runner (no GPU, no model, no lease, no network, no Lean, no cargo)."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dpo_lean_rust_run as lr
import dpo_v4_run as v4

UTC = timezone.utc  # noqa: UP017 - py3.10
V4_FROZEN = {k: copy.deepcopy(getattr(v4, k)) for k in ("SPLIT_ARGS", "EXPECTED_SPLIT", "FROZEN_HELDOUT_CLUSTERS", "RUN_SECONDS")}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access in a CPU test")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(v4, "ollama_resident", lambda *a, **k: None)
    yield
    # never leave a test domain registered in v4's dicts
    for k, v in V4_FROZEN.items():
        setattr(v4, k, copy.deepcopy(v))
    v4.DOMAINS = ("quantum", "bio")


def _tok(*parts: object, n: int = 10) -> str:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return "".join("abcdefghijklmnop"[int(c, 16)] for c in h[:n])


def _rows(cluster: str, split: str) -> list[dict]:
    rows = []
    for k in range(4):
        good = k < 2
        a, b = _tok(cluster, k, "a"), _tok(cluster, k, "b")
        code = f"by\n  intro {a}\n  have {b} := {a}\n  {'exact' if good else 'apply'} {b}.{'le' if good else 'lt'}"
        rows.append({"id": f"{cluster}#c{k}", "cluster": cluster, "prompt": f"import Mathlib\ntheorem t_{_tok(cluster, 'p', n=12)} : P",
                     "code": code, "label": int(good), "kind": "rewrite" if good else "mutant", "split": split,
                     "error_class": None if good else "semantic", "statement_sha256": _tok(cluster, "s", n=16)})
    return rows


def make_assembled(root: Path, *, n_train=44, n_val=16, n_held=48, status="PASS", applied=True,
                   schema="hivemind.jepa_x2.candidates_lean_v1/1") -> Path:
    from hivemind.jepa.nearmiss_dpo_objective import split_clusters_disjoint

    adir = root / "lean_nearmiss_v1" / "assembled"
    adir.mkdir(parents=True)
    pool = [f"tr{c:03d}" for c in range(n_train + n_val)]
    _, val, _ = split_clusters_disjoint([{"cluster": c} for c in pool], val_fraction=lr.TRAINER_VAL_FRACTION,
                                        min_val_clusters=n_val, seed=v4.SPLIT_SEED)
    vset = {v["cluster"] for v in val}
    splits = {"train": [r for c in pool if c not in vset for r in _rows(c, "train")],
              "val": [r for c in sorted(vset) for r in _rows(c, "val")],
              "heldout": [r for c in (f"ho{c:03d}" for c in range(n_held)) for r in _rows(c, "heldout")]}
    files = {}
    for name, rows in splits.items():
        b = "".join(json.dumps(r) + "\n" for r in rows).encode()
        (adir / f"{name}.jsonl").write_bytes(b)
        files[f"{name}.jsonl"] = hashlib.sha256(b).hexdigest()
    (adir.parent / "labels.jsonl").write_bytes(b"{}\n")
    man = {"schema": schema, "status": status, "files": files, "token_filter": {"applied": applied},
           "labels_sha256": hashlib.sha256(b"{}\n").hexdigest(),
           "splits": {n: {"clusters": len({r["cluster"] for r in rows}), "items": len(rows)} for n, rows in splits.items()}}
    (adir / "manifest.json").write_text(json.dumps(man))
    return adir


def _args(adir: Path, out: Path, *extra: str) -> list[str]:
    return ["--data", "lean_v1", "--assembled", str(adir), "--out-dir", str(out), *extra]


# ---------------------------------------------------------------------------------------------- data checks


def test_trainer_val_fraction_matches_builder() -> None:
    import build_jepa_x2_candidates_v3 as b3
    import train_jepa_x2_nearmiss_dpo_t4 as trainer

    assert lr.TRAINER_VAL_FRACTION == b3.TRAINER_VAL_FRACTION
    assert trainer.DEFAULT_LANGUAGE_BY_DOMAIN["lean4"] == "lean4" and trainer.DEFAULT_LANGUAGE_BY_DOMAIN["rust"] == "rust"


@pytest.mark.parametrize("mutate,match", [
    (lambda m: m.update(status="FAIL"), "not PASS"),
    (lambda m: m.update(token_filter={"applied": False}), "token filter"),
    (lambda m: m["files"].update({"val.jsonl": "0" * 64}), "SHA-256"),
    (lambda m: m.update(labels_sha256="1" * 64), "labels_sha256"),
    (lambda m: m.update(schema="other"), "schema"),
    (lambda m: m["splits"]["heldout"].update(clusters=47), "floor"),
])
def test_assembled_refusals(tmp_path: Path, mutate, match) -> None:
    adir = make_assembled(tmp_path)
    m = json.loads((adir / "manifest.json").read_text())
    mutate(m)
    (adir / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(lr.Refused, match=match):
        lr.check_assembled("lean_v1", adir)
    assert lr.main(["plan", *_args(adir, tmp_path / "out", "--dry-run")]) == 2


def test_missing_assembly_refused(tmp_path: Path) -> None:
    with pytest.raises(lr.Refused, match="missing"):
        lr.check_assembled("lean_v1", tmp_path / "nothing")


def test_derivation_is_byte_identical_and_pinned(tmp_path: Path) -> None:
    adir = make_assembled(tmp_path)
    d1, _m1, f1 = lr.derive_data("lean_v1", adir, tmp_path / "out")
    snap = {p.name: p.read_bytes() for p in d1.iterdir()}
    d2, _m2, f2 = lr.derive_data("lean_v1", adir, tmp_path / "out")
    assert snap == {p.name: p.read_bytes() for p in d2.iterdir()} and f1 == f2
    names = {p.name for p in d1.iterdir()}
    assert names == {"lean4_train_candidates.jsonl", "lean4_val_candidates.jsonl", "lean4_trainval_candidates.jsonl",
                     "lean4_heldout_candidates.json", "manifest_v4_layout.json"}
    # tamper with a derived file -> refused
    p = d1 / "lean4_trainval_candidates.jsonl"
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(lr.Refused, match="differs"):
        lr.derive_data("lean_v1", adir, tmp_path / "out")


def test_plan_reproduces_split_and_leaves_v4_domains_alone(tmp_path: Path) -> None:
    adir = make_assembled(tmp_path)
    out = tmp_path / "out"
    assert lr.main(["plan", *_args(adir, out, "--dry-run")]) == 0
    plan = json.loads((out / "lean4" / "plan.json").read_text())
    assert (plan["train"]["clusters"], plan["inner_val"]["clusters"]) == (44, 16)
    assert plan["split_args"] == {"val_fraction": 16 / 60, "min_val_clusters": 16}
    assert plan["floors"]["mixed_clusters"] == 48
    rows = [json.loads(x) for x in (out / "data" / "lean4_trainval_candidates.jsonl").read_text().splitlines()]
    assert all(r["prompt"].endswith(" := ") for r in rows)  # Lean: the declaration's := closes the prompt
    for k, v in V4_FROZEN.items():  # quantum / bio entries untouched
        cur = getattr(v4, k)
        assert {d: cur[d] for d in ("quantum", "bio")} == {d: v[d] for d in ("quantum", "bio")}
    # the trainer commands carry the new domain's split arguments and the v4 recipe
    be = v4.RealBackend(data_dir=out / "data", need_mib=7000, wait_s=0.0, lock=None, free_fn=lambda: None)
    cmd = be.train_cmd("lean4", 1, tmp_path / "o", 5000)
    arg = {cmd[i]: cmd[i + 1] for i in range(2, len(cmd) - 1) if cmd[i].startswith("--")}
    assert (arg["--domain"], arg["--val-fraction"], arg["--min-val-clusters"], arg["--split-seed"]) == ("lean4", str(16 / 60), "16", "20261222")
    assert (arg["--mode"], arg["--beta"], arg["--lr"], arg["--steps"], arg["--seed"]) == ("norm_dpo", "0.5", "2e-05", "400", "20261223")


def test_plan_refuses_when_builder_val_is_not_the_trainer_split(tmp_path: Path) -> None:
    adir = make_assembled(tmp_path)
    # move one val cluster into train and one train cluster into val, keeping counts and SHAs consistent
    tr = [json.loads(x) for x in (adir / "train.jsonl").read_text().splitlines()]
    va = [json.loads(x) for x in (adir / "val.jsonl").read_text().splitlines()]
    a, b = tr[0]["cluster"], va[0]["cluster"]
    tr2 = [r for r in tr if r["cluster"] != a] + [r for r in va if r["cluster"] == b]
    va2 = [r for r in va if r["cluster"] != b] + [r for r in tr if r["cluster"] == a]
    m = json.loads((adir / "manifest.json").read_text())
    for name, rows in (("train", tr2), ("val", va2)):
        bts = "".join(json.dumps(r) + "\n" for r in rows).encode()
        (adir / f"{name}.jsonl").write_bytes(bts)
        m["files"][f"{name}.jsonl"] = hashlib.sha256(bts).hexdigest()
    (adir / "manifest.json").write_text(json.dumps(m))
    assert lr.main(["plan", *_args(adir, tmp_path / "out", "--dry-run")]) == 2


# ---------------------------------------------------------------------------------------------- full dry run + E1


def test_dry_run_end_to_end_writes_final_and_e1_reported_only(tmp_path: Path, capsys) -> None:
    adir = make_assembled(tmp_path)
    out = tmp_path / "out"
    assert lr.main(["run", *_args(adir, out, "--dry-run", "--dry-n-boot", "50", "--e1-boot", "20")]) == 0
    fin = json.loads((out / "lean4" / "final.json").read_text())
    assert fin["verdict"] in ("MET", "NOT_MET", "INCONCLUSIVE") and fin["heldout_accessed"] is True
    e1 = json.loads((out / "lean4" / "e1_report.json").read_text())
    assert e1["reported_only"] is True and e1["verdict_unchanged"] == fin["verdict"]
    s1 = e1["seeds"]["seed1"]
    assert s1["status"] == "OK" and s1["n_items"] == 48 * 4
    assert s1["adapter"]["E1_top10"]["accepted"] == 19 and s1["adapter"]["E1_top10"]["estimable"] is False
    assert "not estimable" in e1["seed1_line"]
    # a second run neither re-scores nor overwrites
    before = {p: p.read_bytes() for p in (out / "lean4").rglob("*.json")}
    assert lr.main(["run", *_args(adir, out, "--dry-run")]) == 0
    assert before == {p: p.read_bytes() for p in (out / "lean4").rglob("*.json")}
    # the data pin refuses a changed builder output
    m = json.loads((adir / "manifest.json").read_text())
    m["note"] = "changed"
    (adir / "manifest.json").write_text(json.dumps(m))
    assert lr.main(["plan", *_args(adir, out, "--dry-run")]) == 2


def test_real_actions_need_hard_stop_without_z(tmp_path: Path) -> None:
    adir = make_assembled(tmp_path)
    assert lr.main(["train", *_args(adir, tmp_path / "o")]) == 2
    assert lr.main(["train", *_args(adir, tmp_path / "o", "--hard-stop-utc", "2026-12-24T06:15:00Z")]) == 2


def test_hard_stop_defers_without_training(tmp_path: Path) -> None:
    adir = make_assembled(tmp_path)
    out = tmp_path / "out"
    data, man, facts = lr.derive_data("lean_v1", adir, out)
    lr.register_domain("lean_v1", facts)
    now = datetime(2026, 12, 24, 6, 0, tzinfo=UTC)
    be = lr.FakeBackend(data_dir=data, n_boot=20)
    run = lr.LeanRustRun(out, be, data_dir=data, manifest_path=man, hard_stop=now, now_fn=lambda: now, log=lambda m: None,
                         derived={"data_mode": "lean_v1", "assembled_manifest_sha256": "x", "v4_layout_manifest_sha256": "y"})
    with pytest.raises(lr.Deferred):
        run.train("lean4")
    assert not [c for c in be.calls if c[0] == "train"]


def _items(labels_scores):
    return [{"cluster": f"c{i // 4}", "label": lab, "prompt": "p", "code": f"x{i}" + "y" * (i % 3)} for i, (lab, _) in enumerate(labels_scores)]


def test_e1_definition_counts_ties_by_frozen_order() -> None:
    # 400 items: A = 40; the top 40 by score contain exactly 8 negatives -> 1000*8 <= 200*40 holds (at the bar)
    ls = [(1, 1.0)] * 32 + [(0, 1.0)] * 8 + [(1, 0.0)] * 168 + [(0, 0.0)] * 192
    items = _items(ls)
    scores = [s for _, s in ls]
    r = lr._false_accepts(items, scores, 1, 10)
    assert (r["accepted"], r["false_accepts"]) == (40, 8)
    rec = {"item_scores": [{"key": lr.item_key(i["prompt"], i["code"]), "adapter": s, "base": 0.0} for i, s in zip(items, scores)]}
    out = lr.e1_for_receipt(items, rec, n_boot=0)
    assert out["adapter"]["E1_top10"]["estimable"] is True and out["adapter"]["E1_top10"]["under_20pct_bar"] is True
    # one more negative in the top decile crosses the bar
    ls2 = [(1, 1.0)] * 31 + [(0, 1.0)] * 9 + [(1, 0.0)] * 169 + [(0, 0.0)] * 191
    items2 = _items(ls2)
    rec2 = {"item_scores": [{"key": lr.item_key(i["prompt"], i["code"]), "adapter": s, "base": 0.0} for i, (_, s) in zip(items2, ls2)]}
    assert lr.e1_for_receipt(items2, rec2, n_boot=0)["adapter"]["E1_top10"]["under_20pct_bar"] is False
    # all-tied base score: the top decile is the first 40 items of the frozen order
    assert lr._false_accepts(items, [0.0] * 400, 1, 10)["false_accepts"] == 8
    assert lr._top(345, 1, 10) == 35 and lr._top(355, 1, 10) == 36 and lr._top(5, 1, 10) == 1


def test_e1_missing_item_scores_is_reported_not_raised() -> None:
    items = _items([(1, 0.0), (0, 0.0), (1, 1.0)])
    assert lr.e1_for_receipt(items, {"item_scores": []})["status"] == "NO_ITEM_SCORES"
    # items the gate dropped as near-duplicates of training code are left out and counted
    rec = {"item_scores": [{"key": lr.item_key(i["prompt"], i["code"]), "adapter": 0.0, "base": 0.0} for i in items[:2]]}
    out = lr.e1_for_receipt(items, rec, n_boot=0)
    assert out["status"] == "OK" and out["n_items"] == 2 and out["not_scored_by_gate"] == 1
