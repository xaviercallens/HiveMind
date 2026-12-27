"""E17-R phases X3R-0 (v8) and X3R-1: samplers, seals, gates, verdict table, preconditions, and a FAKE end-to-end run.

CPU only, synthetic circuits written as real QASM/Python text in disjoint bases. Nothing here is a result: the end-to-end run uses a
one-layer encoder, 4 steps and made-up classes, and its receipt is marked FAKE.
"""
import itertools
import json
import os
import re
import sys
import time
from argparse import Namespace
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import jepax3_x3r0_v8 as z
import jepax3_x3r_trainer as t

sh, x32 = t.sh, t.x32
PLAN_TEXT = (ROOT / t.PLAN).read_text()


# --------------------------------------------------------------------------- synthetic world
def circuit(basis: str, k: int, n: int = 2) -> list[tuple[str, str, tuple[int, ...]]]:
    """Class k in one of three pairwise disjoint bases; only the angles tell the classes apart. Lengths are equal within a basis."""
    a, b, c = (f"{1 + (k // 11 ** e) % 11}*pi/16" for e in range(3))
    two = {"ibm": ("cx", ""), "u_cz": ("cz", ""), "native": ("swap", "")}[basis][0]
    one = {"ibm": [("rz", a), ("sx", ""), ("rz", b), ("sx", ""), ("rz", c)], "u_cz": [("u", f"{a}, {b}, {c}")],
           "native": [("h", ""), ("t", ""), ("s", "")]}[basis]
    if basis == "native":
        one = [one[(k // 3 ** e) % 3] for e in range(5)]
    return [(g, p, (i % n,)) for i, (g, p) in enumerate(one)] + [(two, "", (0, 1))] * (2 if basis == "u_cz" else 1)


def render(lang: str, n: int, ops) -> str:
    if lang == "qasm":
        name = {"u": "u3"}
        body = [f"{name.get(g, g)}{f'({p})' if p else ''} {', '.join(f'q[{i}]' for i in q)};" for g, p, q in ops]
        return "\n".join(["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", *body])
    body = [f"qc.{g}({', '.join(([p] if p else []) + [str(i) for i in q])})" for g, p, q in ops]
    return "\n".join(["from math import pi", "from qiskit import QuantumCircuit", f"qc = QuantumCircuit({n})", *body])


def make_views(n_train=24, n_eval=100) -> list[dict]:
    """Class = 2 or 3 circuits x 2 languages. The first train class also has a rendering whose (n, provenance, language) no other
    class has: a true partner without any C' candidate."""
    out, k = [], 0
    for split, count, variant in (("train", n_train, 0), ("val", n_eval, 6), ("test", n_eval, 8)):
        for c in range(count):
            family = f"qft-2-v{variant}" if c % 2 else f"ghz-2-v{variant}"
            bases = [("ibm", "ibm-O1"), ("u_cz", "u_cz-O1")] + ([("native", "id_hzh")] if split == "train" and c == 0 else [])
            for i, (basis, prov) in enumerate(bases):
                for lang in ("qasm", "python"):
                    ops = circuit(basis, k)
                    out.append({"class_id": f"{family}-c{c:03d}", "family": family, "split": split, "lang": lang, "circuit": i, "prov": prov,
                                "n": 2, "gate_count": len(ops), "depth": len(ops), "text": render(lang, 2, ops)})
            k += 1
    return out


def fake_tokenize(texts: list[str]) -> list[list[int]]:
    vocab: dict[str, int] = {}
    return [[vocab.setdefault(w, len(vocab)) for w in re.findall(r"\w+|[^\w\s]", s)] for s in texts]


@pytest.fixture(scope="module")
def kept():
    views = make_views()
    return t.keep_rules(views, fake_tokenize([v["text"] for v in views]), [])


@pytest.fixture(scope="module")
def train(kept):
    return [v for v in kept if v["split"] == "train"]


@pytest.fixture(scope="module")
def pairs(train):
    return t.TrainPairs(train)


def sampler(arm, pairs, seed=1, p=64):
    return t.Sampler(arm, pairs, [np.asarray([i]) for i in range(len(pairs.key))], seed, p)


# --------------------------------------------------------------------------- arms A' and C'
def test_a_positives_are_surface_hard_same_class_and_c_partners_are_matched_wrong_world(train, pairs):
    for step in range(5):
        for a, b, c in sampler("A", pairs).triples(step):
            va, vb, vc = train[a], train[b], train[c]
            assert va["class_id"] == vb["class_id"] and a != b                                 # A': one unitary
            assert vc["class_id"] != va["class_id"]                                            # C': never the anchor's class
            assert max(pairs.gm[a] @ pairs.gm[b], pairs.gm[a] @ pairs.gm[c]) <= 0.5 + 1e-9        # both surface-hard
            assert (vc["n"], vc["prov"], vc["lang"]) == (vb["n"], vb["prov"], vb["lang"])
            assert max(vc["tokens"], vb["tokens"]) <= 1.25 * min(vc["tokens"], vb["tokens"]) + 1e-9


def test_each_c_partner_rule_rejects_its_own_decoy():
    """One candidate obeys every rule; every other one breaks exactly one of them."""
    def view(cls, basis, prov="u_cz-O1", lang="qasm", n=2, tokens=100, split="train"):
        return {"class_id": cls, "split": split, "lang": lang, "prov": prov, "n": n, "tokens": tokens, "text": render(lang, n, circuit(basis, 5, n))}
    views = [view("x", "ibm", "ibm-O1"), view("x", "u_cz"), view("y", "u_cz", tokens=125),
             view("x", "u_cz"), view("y", "ibm"), view("y", "u_cz", tokens=126), view("y", "u_cz", tokens=79),
             view("y", "u_cz", prov="u_cz-O0"), view("y", "u_cz", lang="python"), view("y", "u_cz", n=3)]
    assert t.TrainPairs(views).cprime(0, 1).tolist() == [2]


def test_both_arms_use_the_same_anchors_in_the_same_slots(pairs):
    for seed, step in itertools.product(t.SEEDS, range(4)):
        a1, b1, w1 = sampler("A", pairs, seed).batch(step)
        a2, b2, w2 = sampler("C", pairs, seed).batch(step)
        assert [int(x[0]) for x in a1] == [int(x[0]) for x in a2]
        assert all(int(x[0]) != int(y[0]) for x, y in zip(b1, b2))
        assert (w1 == 1).all() and (w2 == 1).all()                                            # no family edge, weight 1.0
    assert [int(x[0]) for x in sampler("A", pairs, 1).batch(0)[0]] != [int(x[0]) for x in sampler("A", pairs, 2).batch(0)[0]]


def test_a_draw_without_a_c_candidate_is_excluded_from_both_arms_and_reported(train, pairs):
    lonely = {i for i, v in enumerate(train) if v["prov"] == "id_hzh"}
    assert len(lonely) == 2 and all(len(pairs.cprime(a, b)) == 0 for b in lonely for a in pairs.partners[b])
    drawn = [x for step in range(40) for x in sampler("A", pairs).triples(step)]
    assert not lonely & {b for _, b, _ in drawn}          # never a positive of A' although it is a true surface-hard partner
    assert lonely & {a for a, _, _ in drawn}              # still an anchor: its own partners have candidates
    s = pairs.supply()
    assert s["excluded_ordered_pairs"] == sum(len(pairs.cprime(a, b)) == 0 for a in pairs.anchors for b in pairs.partners[a]) == 8
    assert s["anchors_without_any_valid_pair"] == 0 and 0 < s["redraw_probability"] < 0.1


def test_supply_agrees_with_the_registered_count_on_designated_pairs(train, pairs):
    des = sh.designated_pairs(train, pairs.gm, list(range(len(train))))
    want = sh.cprime_supply(train, pairs.gm, list(range(len(train))), des)
    mine = [len(pairs.cprime(x, y)) for a, b in des.values() for x, y in ((a, b), (b, a))]
    assert want["anchors_with_ge1_partner"] == sum(n >= 1 for n in mine) and want["median_candidates"] == np.median(mine)


def test_samplers_refuse_evaluation_renderings(kept):
    with pytest.raises(x32.LeakError):
        t.TrainPairs([v for v in kept if v["split"] != "test"])


# --------------------------------------------------------------------------- scores
def test_baselines_equal_the_registered_function(kept, train):
    val = [v for v in kept if v["split"] == "val"]
    feats = sh.build_features(kept)
    idx = [i for i, v in enumerate(kept) if v["split"] == "val"]
    des = sh.designated_pairs(kept, feats["gm"], idx)
    ref = t.surface_ref(train)
    want = sh.baselines_on(kept, idx, des, feats, ref["edges"], ref["mean"], ref["sd"])
    got = t.surface_baselines(val, {c: (i - idx[0], j - idx[0]) for c, (i, j) in des.items()}, ref)
    assert set(got) == set(want) == {*t.G2_BASELINES, "B3_nuisance_only"}
    for k in want:
        assert got[k]["r1"] == pytest.approx(want[k]["r1"]) and got[k]["mrr"] == pytest.approx(want[k]["mrr"])
        assert np.mean(list(got[k]["per_class_r1"].values())) == pytest.approx(got[k]["r1"])


def test_embedding_scores_r5_uses_the_same_gallery_and_collapse_gives_chance():
    views = [{"class_id": c} for c in "aabbccddee"]
    des = {c: (2 * i, 2 * i + 1) for i, c in enumerate("abcde")}
    perfect = t.embedding_scores(np.repeat(np.eye(5), 2, axis=0), views, des)
    assert perfect["r1"] == perfect["r5"] == 1.0
    flat = t.embedding_scores(np.ones((10, 5)), views, des)          # gallery: the partner and 8 others, all tied
    assert flat["r1"] == pytest.approx(1 / 9) and flat["r5"] == pytest.approx(5 / 9)
    with pytest.raises(t.Abort):
        t.embedding_scores(np.full((10, 5), np.nan), views, des)


# --------------------------------------------------------------------------- gates and verdict (section 5)
def test_gate_constants_are_the_registered_ones():
    assert t.sha256_file(ROOT / t.PLAN) == t.PLAN_SHA256
    assert (t.G1_MIN, t.G2_MIN, t.G3_RATIO, t.FLOOR) == (0.01, 0.0, 0.4, 0.03)
    for text in ("R@1(A') − R@1(C') **≥ +0.01** and 95 % CI lower bound **> 0**", "**> 0** with 95 % CI lower bound **> 0**",
                 "RankMe(A') ≥ 0.4 × RankMe(C')", "max(R@1(A'), R@1(C')) ≥ 0.03"):
        assert text in PLAN_TEXT
    assert (sh.POS_COS_MAX, sh.SURFACE_MAX, sh.NUISANCE_MAX, sh.MIN_EVAL_CLASSES) == (0.5, 0.30, 0.10, 96)
    assert sh.CPRIME_LEN_TOL == pytest.approx(np.log(1.25))
    assert t.SEEDS == (1, 2, 3) and t.RUNS == ("A1", "C1", "A2", "C2", "A3", "C3")
    assert (t.REAL.steps_nominal, t.REAL.steps_floor, t.REAL.budget_s, t.REAL.pairs_per_batch, t.REAL.bootstrap) == (1500, 1000, 10800, 64, 10000)
    assert (t.REAL.layers, t.REAL.hidden, x32.SIGREG_LAMBDA, x32.VRAM_FREE_MIN_MIB, t.LEASE_MAX_S) == (4, 512, 0.05, 4300, 2400)


def make_gates(ac=0.05, ac_lo=0.01, sf=0.05, sf_lo=0.01, r1=(0.3, 0.25), signs=(0.1, 0.1, 0.1), rank=(10.0, 20.0)):
    return t.gates({"mean": ac, "ci95": [ac_lo, 1]}, {"mean": sf, "ci95": [sf_lo, 1]}, "B5", dict(zip("AC", r1)),
                   {"A": dict(zip(t.SEEDS, signs)), "C": dict.fromkeys(t.SEEDS, 0.0)}, dict(zip("AC", rank)))


@pytest.mark.parametrize("gate,change,ok", [
    ("G1", {"ac": 0.01}, True), ("G1", {"ac": 0.0099}, False), ("G1", {"ac_lo": 0.0}, False),
    ("G2", {"sf": 0.001, "sf_lo": 0.0001}, True), ("G2", {"sf": 0.0}, False), ("G2", {"sf_lo": 0.0}, False),
    ("G3", {"rank": (8.0, 20.0)}, True), ("G3", {"rank": (7.9, 20.0)}, False),
    ("G4", {"signs": (0.1, 0.1, 0.0)}, False), ("G4", {"signs": (0.001, 0.1, 0.1)}, True),
    ("floor", {"r1": (0.029, 0.03)}, True), ("floor", {"r1": (0.0299, 0.0299)}, False)])
def test_gate_boundaries(gate, change, ok):
    g = make_gates(**change)
    assert g[gate]["pass"] is ok and all(v["pass"] for k, v in g.items() if k != gate)


def test_verdict_table_over_all_64_combinations():
    """Each row of the table in section 5, written as its own predicate; exactly one row applies to every combination."""
    for pre, g1, g2, g3, g4, floor in itertools.product((True, False), repeat=6):
        rows = {"MET": pre and g1 and g2 and g3 and g4 and floor,
                "NOT_MET": pre and ((not g2) or (floor and not g1)),
                "INCONCLUSIVE": pre and ((g1 and g2 and not (g3 and g4)) or (g2 and not floor)),
                "NOT_RUN": not pre}
        got = t.verdict(pre, {k: {"pass": v} for k, v in (("G1", g1), ("G2", g2), ("G3", g3), ("G4", g4), ("floor", floor))})
        assert [k for k, v in rows.items() if v] == [got]
    assert t.verdict(True, None) == "NOT_RUN"


# --------------------------------------------------------------------------- preconditions
def test_only_the_complete_x3_0_receipt_is_accepted(tmp_path):
    assert t.check_x3_0(ROOT / "artifacts" / "experiments")["pass"]                          # the committed one
    good = {"schema": "hivemind.jepa_x.rescore.v1", "verdict": "BASELINE_RECORDED", "per_seed": [{"seed": s} for s in range(1, 6)]}
    p = tmp_path / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_x.json"
    bad = [good | {"partial": True}, good | {"per_seed": []}, good | {"per_seed": good["per_seed"][:4]}, good | {"verdict": "NOT_RUN"},
           {k: v for k, v in good.items() if k != "schema"}, [], {"per_seed": [1, 2, 3, 4, 5]}]
    for d in bad:
        p.write_text(json.dumps(d))
        assert not t.check_x3_0(tmp_path)["pass"], d
    p.write_text('{"half": ')
    assert not t.check_x3_0(tmp_path)["pass"]
    p.write_text(json.dumps(good))
    assert t.check_x3_0(tmp_path)["pass"]


def seal(r: dict) -> dict:
    return r | {"receipt_sha256": t.digest(r, "receipt_sha256")}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Data folder, tokenizer file and an X3R-0 receipt made by the real analysis code on the synthetic views."""
    d = tmp_path_factory.mktemp("fake")
    views = make_views()
    (d / "views.jsonl").write_text("".join(json.dumps(v) + "\n" for v in views))
    (d / "tokenizer.json").write_text("{}")
    k = t.keep_rules(views, fake_tokenize([v["text"] for v in views]), [])
    registered = json.loads((ROOT / "artifacts/experiments/E_JEPAX3_X3R0_SURFACE_HARD_2026-12-23.json").read_text())
    res = z.analyse(k, registered)
    assert res["reproduces_registered"]["pass"] is False      # made-up data does not reproduce the registered values, and that is seen
    r = {"schema": t.X3R0_SCHEMA, "mode": "FAKE", "verdict": "G0PPP_PASS", "identity": {"pass": True}, "plan_sha256": t.PLAN_SHA256,
         "views_sha256": t.sha256_file(d / "views.jsonl"), "tokenizer_sha256": t.sha256_file(d / "tokenizer.json"),
         "core_collisions": {"test_families_dropped": []}, **res, "reproduces_registered": {"pass": True}}
    (d / "x3r0.json").write_text(json.dumps(seal(r)))
    return d


def test_x3r0_analysis_scores_validation_only(world):
    r = json.loads((world / "x3r0.json").read_text())
    assert r["g0_triple_prime"]["condition"]["pass"], r["g0_triple_prime"]            # the synthetic world passes G0''' by itself
    assert r["g0_triple_prime"]["split"] == "val" and len(r["designated_pairs"]["test"]) == 100
    assert "test" not in r["counts_train_val"]["positive_supply"] and "test" not in r["counts_train_val"]["designated_pairs"]


@pytest.mark.parametrize("change", [
    {"verdict": "NOT_RUN"}, {"identity": {"pass": False}}, {"reproduces_registered": {"pass": False}}, {"views_sha256": "0"}, {"tokenizer_sha256": "0"},
    {"plan_sha256": "0"}, {"schema": "hivemind.e17r.x3r_0.surface_hard.v1"}, {"designated_pairs": {}}, {"g0_triple_prime": {}}])
def test_incomplete_or_foreign_x3r0_receipt_is_refused(world, tmp_path, change):
    good = json.loads((world / "x3r0.json").read_text())
    check = lambda p: t.check_x3r0(p, world / "views.jsonl", world / "tokenizer.json")["pass"]
    assert check(world / "x3r0.json") and not check(tmp_path / "absent.json")
    p = tmp_path / "r.json"
    p.write_text(json.dumps(seal(good | change)))
    assert not check(p)
    p.write_text(json.dumps(good | {"note": "edited after sealing"}))
    assert not check(p)


def test_identity_check_sees_one_changed_train_byte(tmp_path):
    for name in ("old", "new"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "views.jsonl").write_text("".join(json.dumps(v) + "\n" for v in make_views(4, 4)))
        (tmp_path / name / "arm_c_pairs.jsonl").write_text("{}\n")
    assert z.identity(tmp_path / "old", tmp_path / "new")["pass"]
    p = tmp_path / "new" / "views.jsonl"
    text = p.read_text()
    p.write_text(text.replace('"depth": 6', '"depth":  6', 1))            # same JSON value, one more byte
    assert not z.identity(tmp_path / "old", tmp_path / "new")["pass"]


def test_core_collision_check_finds_the_known_collision():
    pytest.importorskip("stim")
    pytest.importorskip("qiskit")
    import jepax3_x31_goodviews as x31
    assert z.core_collisions(x31, (7,), tuple(range(7))) == [["stabilizer-2-v7", "stabilizer-2-v6"]]


# --------------------------------------------------------------------------- lease, guards, command line
HELPER = """
import time
LOG = []
def wait_and_acquire(holder, purpose, ttl_s, timeout_s=0, pid=None):
    LOG.append(("acquire", holder, ttl_s, pid)); return timeout_s > 0
def status(): return {"holder": LOG[-1][1]}
def release(holder): open(__file__ + ".released", "w").write(holder)
"""


def test_lease_is_bounded_and_released_on_error(tmp_path):
    h = tmp_path / "lease.py"
    h.write_text(HELPER)
    released = tmp_path / "lease.py.released"

    def free_memory():
        assert not released.exists()                          # memory goes back before the lease does
        raise RuntimeError("even a failing clean-up releases the lease")
    with pytest.raises(RuntimeError), t.gpu_lease(h, 5, free_memory) as holds:
        assert holds()
        raise t.Abort("stop")
    assert released.read_text().endswith(str(os.getpid()))
    with pytest.raises(t.Abort), t.gpu_lease(h, 0):
        pytest.fail("ran without the lease")


def test_guard_stops_on_low_vram_lost_lease_and_deadline(monkeypatch):
    cuda = Namespace(type="cuda")
    monkeypatch.setattr(x32, "vram_guard", lambda d: {"free_mib": 5000})
    g = t.Guard(cuda, lambda: True, time.time() + 60)
    g()
    assert g.min_free_mib == 5000 and g.fits(30) and not g.fits(90)
    with pytest.raises(t.Abort):
        t.Guard(cuda, lambda: False, time.time() + 60)()
    with pytest.raises(t.Abort):
        t.Guard(cuda, lambda: True, time.time() - 1)()

    def low(_):
        raise t.Abort("VRAM")
    monkeypatch.setattr(x32, "vram_guard", low)
    with pytest.raises(t.Abort):
        g()


def test_sources_have_no_import_time_environment_change_no_eval_call_and_the_indexed_device():
    for f in ("jepax3_x3r_trainer.py", "jepax3_x3r0_v8.py"):
        src = (ROOT / "scripts" / f).read_text()
        assert ".eval()" not in src and "CUDA_VISIBLE_DEVICES" not in src and "os.environ" not in src
        assert "/mnt/" not in src and "/home/" not in src
    assert 'ap.add_argument("--device", default="cuda:0")' in (ROOT / "scripts" / "jepax3_x3r_trainer.py").read_text()


# --------------------------------------------------------------------------- FAKE end-to-end run on synthetic data
TINY = t.replace(x32.REAL, layers=1, hidden=16, heads=2, ffn=32, pairs_per_batch=4, steps_nominal=4, steps_floor=2, step_quantum=1, probe_steps=1,
                 n_runs=6, bootstrap=200, save_every=2, eval_batch=64, h3_train_circuits=16, vram_check_every=1)


def fake_args(world, out, **kw):
    return Namespace(**({"data": str(world), "tokenizer": str(world / "tokenizer.json"), "out": str(out), "x3r0_receipt": str(world / "x3r0.json"),
                         "receipt": str(out / "must_not_exist.json"), "lease": "unused", "lease_wait": 1, "not_after": None, "device": "cpu",
                         "check_only": False} | kw))


@pytest.fixture(scope="module")
def finished(world, tmp_path_factory):
    """One complete FAKE run, with a record of what was known when each surface baseline was computed."""
    pytest.importorskip("torch")
    out, seen, orig = tmp_path_factory.mktemp("run"), [], t.surface_baselines

    def spy(views, *a):
        seen.append(({v["split"] for v in views}, (out / "val_selection.json").exists(), (out / "test_claim.json").exists()))
        return orig(views, *a)
    t.surface_baselines = spy
    try:
        run = t.Run(fake_args(world, out), TINY, fake=True)
        v = run.execute(fake_tokenize)
    finally:
        t.surface_baselines = orig
    return run, v, seen


def test_fake_run_end_to_end(finished):
    run, v, seen = finished
    r = json.loads((run.out / "receipt.json").read_text())
    assert r["mode"].startswith("FAKE") and r["verdict"] == "FAKE_" + v and v in ("MET", "NOT_MET", "INCONCLUSIVE")
    assert not (run.out / "must_not_exist.json").exists()                    # a fake receipt is never published
    assert r["receipt_sha256"] == t.digest(r, "receipt_sha256")
    assert r["inputs_sha256"]["plan"] == t.PLAN_SHA256 and r["inputs_sha256"]["x3r_0_receipt"] and r["inputs_sha256"]["x3_0_receipt"]
    assert r["parts"][0]["runs"] == [*t.RUNS, "scoring"]
    assert set(r["results"]["gates"]) == {"G1", "G2", "G3", "G4", "floor"} and r["results"]["test_classes"] == 100
    assert r["training"]["A1"]["init_hash"] == r["training"]["C1"]["init_hash"] != r["training"]["A2"]["init_hash"]
    assert len(r["test_files_sha256"]) == 10                                  # 6 trained, 3 step-0 encoders, baselines
    assert seen == [({"test"}, True, True)]                                   # B1-B5 on test: once, after the freeze and the claim


def test_best_surface_baseline_is_chosen_on_test_and_differences_are_paired(finished):
    run, _, _ = finished
    r = json.loads((run.out / "receipt.json").read_text())["results"]
    base = {k: v["r1"] for k, v in r["surface_baselines_test"].items() if not k.startswith("B3")}
    g2 = r["gates"]["G2"]
    assert base[g2["best"]] == max(base.values())
    assert g2["A_minus_best_surface"]["mean"] == pytest.approx(r["r1"]["A"]["mean"] - max(base.values()))
    assert r["gates"]["G1"]["A_minus_C"]["mean"] == pytest.approx(r["r1"]["A"]["mean"] - r["r1"]["C"]["mean"])


def test_test_split_is_sealed_until_the_checkpoints_are_frozen(world, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    run = t.Run(fake_args(world, tmp_path), TINY, fake=True)
    assert run.preconditions() is None
    run.load(fake_tokenize)
    monkeypatch.setattr(t, "surface_baselines", lambda *a: pytest.fail("a baseline touched test before the freeze"))
    monkeypatch.setattr(x32, "encode", lambda *a: pytest.fail("an encoder touched test before the freeze"))
    with pytest.raises(t.Abort, match="sealed"):
        run.score_test(torch.device("cpu"), lambda: None)


def test_test_split_is_never_scored_twice(finished, world, monkeypatch, tmp_path):
    import shutil
    torch = pytest.importorskip("torch")
    run, _, _ = finished
    monkeypatch.setattr(t, "surface_baselines", lambda *a: pytest.fail("second scoring"))
    monkeypatch.setattr(x32, "encode", lambda *a: pytest.fail("second scoring"))
    run.score_test(torch.device("cpu"), lambda: None)                          # same freeze: every item is read back, none recomputed
    out = tmp_path / "copy"
    shutil.copytree(run.out, out)
    again = t.SealedTest(run.test._split, run.test._pairs, out)
    val = json.loads((out / "val_selection.json").read_text())
    other = val | {"scored": "another selection"}
    (out / "val_selection.json").write_text(json.dumps(other | {"freeze_sha256": t.digest(other, "freeze_sha256")}))
    with pytest.raises(t.Abort, match="already claimed"):
        again.open()
    (out / "val_selection.json").write_text(json.dumps(other))                 # edited without a new freeze
    with pytest.raises(t.Abort, match="changed"):
        again.open()
    (out / "val_selection.json").write_text(json.dumps(val))
    with (out / "C2" / val["selection"]["C2"]["file"]).open("ab") as f:        # a checkpoint changed after the freeze
        f.write(b"x")
    with pytest.raises(t.Abort, match="changed after the freeze"):
        again.open()
    receipt = tmp_path / "published.json"
    receipt.write_text("{}")
    with pytest.raises(t.Abort, match="scored once"):
        t.Run(fake_args(world, tmp_path / "new", receipt=str(receipt)), TINY, fake=True).execute(fake_tokenize)


def test_parts_hold_whole_runs_and_resume(world, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(t.Guard, "fits", lambda self, seconds: False)
    with pytest.raises(t.Abort, match="not enough time"):                     # a run is never started if it cannot finish
        t.Run(fake_args(world, tmp_path), TINY, fake=True).execute(fake_tokenize)
    (tmp_path / "part_01.json").unlink()

    def two_runs_per_part(self, seconds):
        return sum((tmp_path / k / "done.json").exists() for k in t.RUNS) < 2 * (1 + len(list(tmp_path.glob("part_*.json"))))
    monkeypatch.setattr(t.Guard, "fits", two_runs_per_part)
    ends = [t.Run(fake_args(world, tmp_path), TINY, fake=True).execute(fake_tokenize) for _ in range(3)]
    parts = [json.loads(p.read_text())["runs"] for p in sorted(tmp_path.glob("part_*.json"))]
    assert ends == ["PART_DONE"] * 3 and parts == [["A1", "C1"], ["A2", "C2"], ["A3", "C3"]]
    monkeypatch.setattr(t.Guard, "fits", lambda self, s: True)
    changed = t.replace(TINY, dropout=0.2)
    with pytest.raises(t.Abort, match="changed since the first part"):
        t.Run(fake_args(world, tmp_path), changed, fake=True).execute(fake_tokenize)
    assert t.Run(fake_args(world, tmp_path), TINY, fake=True).execute(fake_tokenize) in ("MET", "NOT_MET", "INCONCLUSIVE")


def test_interrupted_run_resumes_bit_exactly(world, tmp_path, train, pairs):
    torch = pytest.importorskip("torch")
    ids = [np.asarray(v["raw"], dtype=np.int64) % 50 + 3 for v in train]

    def go(d, guard):
        return t.train_run("C", 1, t.Sampler("C", pairs, ids, 1, 4), 60, TINY, 4, d, torch.device("cpu"), guard, lambda *_: None)
    straight, ticks = go(tmp_path / "s", lambda: None), []

    def stop_at_3():
        ticks.append(1)
        if len(ticks) == 3:
            raise t.Abort("VRAM")
    with pytest.raises(t.Abort):
        go(tmp_path / "c", stop_at_3)
    resumed = go(tmp_path / "c", lambda: None)
    assert resumed["resumed_at"] == [2] and resumed["tokens"] == straight["tokens"] and resumed["final"] == straight["final"]
    a, b = (torch.load(tmp_path / d / "cand_00004.pt") for d in "sc")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_the_timing_probe_is_guarded(world, tmp_path):
    torch = pytest.importorskip("torch")
    run = t.Run(fake_args(world, tmp_path), TINY, fake=True)
    run.load(fake_tokenize)

    def stop():
        raise t.Abort("VRAM")
    with pytest.raises(t.Abort, match="VRAM"):
        run.probe(torch.device("cpu"), stop)
    assert not (tmp_path / "probe.json").exists()


def test_failed_precondition_is_not_run_before_any_data_or_training(world, tmp_path):
    pytest.importorskip("torch")
    run = t.Run(fake_args(world, tmp_path, x3r0_receipt=str(tmp_path / "absent.json")), TINY, fake=True)
    assert run.execute(lambda texts: pytest.fail("data loaded")) == "NOT_RUN"
    assert json.loads((tmp_path / "status.json").read_text())["reason"] == "precondition failed: x3r_0"
    with pytest.raises(t.Abort, match="GPU"):                                  # a real run never falls back to the CPU
        t.Run(fake_args(world, tmp_path / "cpu"), TINY, fake=False).execute(fake_tokenize)
