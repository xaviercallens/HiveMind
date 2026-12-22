"""E17 phase X3-2 trainer/evaluator (scripts/jepax3_x32_trainer.py): data rules, arms, guards, metrics, gates, verdicts.

Not project dependencies: numpy/torch are needed (skipped elsewhere); the oracle and real-data tests also need qiskit/stim
and the X3-1 export on disk. CPU only.
"""
import importlib.util
import json
import random
import sys
from argparse import Namespace
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("jepax3_x32_trainer", ROOT / "scripts" / "jepax3_x32_trainer.py")
t = importlib.util.module_from_spec(_SPEC)
sys.modules["jepax3_x32_trainer"] = t  # dataclasses look the module up while the class is created
_SPEC.loader.exec_module(t)

DATA = Path("/mnt/disks/disk-socrateai-local-1/agora_control/exports/e_jepax3_x31")
TOKENIZERS = sorted(Path.home().glob(".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct/snapshots/*/tokenizer.json"))
G0P = ROOT / "artifacts" / "experiments" / t.G0PRIME_RECEIPT
TINY = t.Cfg(layers=1, hidden=16, heads=2, ffn=32, pairs_per_batch=4, steps_nominal=6, steps_floor=4, step_quantum=1,
             budget_s=1e9, probe_steps=2, bootstrap=200, save_every=2, eval_batch=8, h3_train_circuits=8)


# --------------------------------------------------------------------------- synthetic world
def synth_views(families=None, classes=3, circuits=2, seed=0):
    """Each class: `circuits` circuits x (qasm, python). Text tokens = class-specific words + style noise."""
    rng = random.Random(seed)
    families = families or {"train": ["qft-2-v0", "qft-2-v1", "ghz-3-v0"], "val": ["qft-2-v6", "ghz-3-v6"],
                            "test": ["qft-2-v7", "ghz-3-v7"]}
    views = []
    for split, fams in families.items():
        for f in fams:
            for c in range(classes):
                cid = f"{f}-c{c:02d}"
                for k in range(circuits):
                    for lang in ("qasm", "python"):
                        body = " ".join(f"g{f}{c}{j}" for j in range(4)) + " " + " ".join(f"n{rng.randint(0, 3)}" for _ in range(3))
                        text = (f"OPENQASM 2.0; qreg q[2]; {body} {k}" if lang == "qasm"
                                else f"from qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\n{body} {k}")
                        views.append({"class_id": cid, "family": f, "split": split, "lang": lang, "circuit": k,
                                      "prov": ["source", "ibm-O1", "u_cz-O0", "rot_cx-O2"][k % 4], "n": 2,
                                      "gate_count": 4, "depth": 3, "text": text})
    return views


VOC: dict = {}


def fake_tok(texts):
    return [[VOC.setdefault(w, len(VOC) + 10) for w in s.split()] for s in texts]


def synth_pairs(views):
    train = [i for i, v in enumerate(views) if v["split"] == "train"]
    out = []
    for i in train:
        j = next(j for j in train if views[j]["class_id"] != views[i]["class_id"] and views[j]["lang"] == views[i]["lang"])
        out.append({"a": i, "b": j})
    return out


def synth_data(**kw):
    views = synth_views(**kw)
    return t.prepare_data(views, fake_tok([v["text"] for v in views]), synth_pairs(views), smoke=False)


# --------------------------------------------------------------------------- A3 / A4 filter and leaks
def test_filter_order_matches_g0prime_rules():
    views = synth_views()
    lengths = [10] * len(views)
    # one train class loses all but one rendering to the token limit -> the class is dropped entirely
    cls = [i for i, v in enumerate(views) if v["class_id"] == "qft-2-v0-c00"]
    for i in cls[1:]:
        lengths[i] = t.MAX_TOKENS + 1
    lengths[cls[0]] = t.MAX_TOKENS  # exactly 512 is kept by the length rule
    for v in views:  # put the collision family in val and test
        if v["family"] == "ghz-3-v6":
            v["family"] = "stabilizer-2-v6"
        if v["family"] == "ghz-3-v7":
            v["family"] = "stabilizer-2-v7"
    kept, rep = t.filter_views(views, lengths)
    ids = {v["class_id"] for v in kept}
    assert "qft-2-v0-c00" not in ids
    assert rep["excluded_over_limit"] == len(cls) - 1
    assert rep["test_family_dropped"] == ["stabilizer-2-v7"]
    assert any(v["family"] == "stabilizer-2-v6" for v in kept)        # val keeps v6
    assert not any(v["family"] == "stabilizer-2-v7" for v in kept)    # test loses v7
    assert all(v["line"] == views.index(next(w for w in views if w["text"] == v["text"])) for v in kept[:5])


def test_leaked_test_class_is_detected():
    views = synth_views()
    kept, _ = t.filter_views(views, [5] * len(views))
    t.check_splits(kept)
    leaked = dict(next(v for v in kept if v["split"] == "test"), split="train")
    with pytest.raises(t.LeakError):
        t.check_splits(kept + [leaked])


def test_shared_text_across_splits_is_detected():
    views = synth_views()
    kept, _ = t.filter_views(views, [5] * len(views))
    a = next(v for v in kept if v["split"] == "val")
    b = dict(next(v for v in kept if v["split"] == "train"), text=a["text"])
    with pytest.raises(t.LeakError):
        t.check_splits([v for v in kept if v["split"] != "train"] + [b])


def test_arm_c_mapping_uses_unfiltered_lines_and_rejects_bad_pairs():
    views = synth_views()
    lengths = [5] * len(views)
    lengths[1] = t.MAX_TOKENS + 5  # one endpoint filtered out
    kept, _ = t.filter_views(views, lengths)
    pairs = [{"a": 0, "b": 1}, {"a": 0, "b": 4}]
    arr, rep = t.map_arm_c(pairs, kept)
    assert rep == {"pairs_in_file": 2, "pairs_kept": 1, "pairs_lost_to_filter": 1}
    a, b = arr[0]
    assert kept[a]["line"] == 0 and kept[b]["line"] == 4
    with pytest.raises(ValueError):          # same class is not a surface-matched NON-equivalent pair
        t.map_arm_c([{"a": 0, "b": 2}], kept)
    test_line = next(i for i, v in enumerate(views) if v["split"] == "test")
    with pytest.raises(t.LeakError):         # an arm C partner from test is a leak
        t.map_arm_c([{"a": 0, "b": test_line}], kept)


def test_vocab_is_train_only():
    d = synth_data()
    unk = {s: float(np.mean([np.mean(d.ids[i] == t.UNK) for i in p])) for s, p in d.split_pos.items()}
    assert unk["train"] == 0.0 and unk["test"] > 0.0   # test-only words are UNK, never in the embedding table


def test_smoke_subset_never_touches_real_val_or_test(monkeypatch):
    fams = {"train": [f"qft-2-v{i}" for i in range(6)] + [f"ghz-3-v{i}" for i in range(6)],
            "val": ["qft-2-v6", "ghz-3-v6"], "test": ["qft-2-v7", "ghz-3-v7"]}
    views = synth_views(families=fams)
    monkeypatch.setattr(t, "SMOKE_TRAIN_PAIRS", 3)
    d = t.prepare_data(views, fake_tok([v["text"] for v in views]), synth_pairs(views), smoke=True)
    real_eval = {i for i, v in enumerate(views) if v["split"] != "train"}
    assert not any(v["line"] in real_eval for v in d.views)           # real val/test never enter smoke
    assert len(d.split_pos["val"]) and len(d.split_pos["test"]) and len(d.arm_c)
    assert all(v["smoke_from"] == "train" for v in d.views)
    t.check_splits(d.views)                                         # pseudo splits are family-disjoint


# --------------------------------------------------------------------------- arms
def test_samplers_deterministic_and_arm_semantics():
    d = synth_data()
    for arm in t.ARMS:
        s = t.PairSampler(arm, d, 1, 16)
        a1, b1, w1 = s.batch(7)
        a2, b2, w2 = t.PairSampler(arm, d, 1, 16).batch(7)
        assert all((x == y).all() for x, y in zip(a1 + b1, a2 + b2)) and (w1 == w2).all()
    sa = t.PairSampler("A", d, 1, 256)
    _a, _b, w = sa.batch(0)
    assert np.allclose(np.unique(w), [t.FAMILY_WEIGHT, t.SAME_CLASS_WEIGHT])
    assert abs(np.mean(w == t.FAMILY_WEIGHT) - t.ARM_A_FAMILY_PROB) < 0.1


def test_arm_a_positives_follow_the_graph():
    d = synth_data()
    key = {d.ids[i].tobytes(): d.views[i] for i in d.split_pos["train"]}
    a, b, w = t.PairSampler("A", d, 2, 200).batch(3)
    for x, y, wt in zip(a, b, w):
        va, vb = key[x.tobytes()], key[y.tobytes()]
        assert va["split"] == vb["split"] == "train" and va["family"] == vb["family"]
        assert (va["class_id"] == vb["class_id"]) == (wt == t.SAME_CLASS_WEIGHT)


def test_arm_b_corrupts_one_rendering():
    rng = np.random.default_rng(0)
    seq = np.arange(10, 110)
    for _ in range(50):
        c = t.corrupt(seq, rng)
        assert 0 < len(c) <= len(seq) and not np.array_equal(c, seq)
        if len(c) == len(seq):
            changed = c != seq
            assert (c[changed] == t.MASK).all()
        else:
            assert set(c.tolist()) <= set(seq.tolist())   # deletion only
    d = synth_data()
    a, b, _ = t.PairSampler("B", d, 1, 32).batch(0)
    assert any(not np.array_equal(x, y) for x, y in zip(a, b))


def test_arm_c_pairs_are_not_same_class():
    d = synth_data()
    a, b, w = t.PairSampler("C", d, 1, 64).batch(5)
    key = {d.ids[i].tobytes(): d.views[i]["class_id"] for i in d.split_pos["train"]}
    assert all(key[x.tobytes()] != key[y.tobytes()] for x, y in zip(a, b)) and (w == 1).all()


# --------------------------------------------------------------------------- model, loss, resume
def test_same_init_across_arms_per_seed():
    d = synth_data()
    hashes = {}
    for arm in t.ARMS:
        t.PairSampler(arm, d, 1, 4).batch(0)  # samplers must not touch the torch RNG
        hashes[arm] = t.state_hash(t.build_model(1, TINY, d.vocab_size))
    assert len(set(hashes.values())) == 1
    assert t.state_hash(t.build_model(2, TINY, d.vocab_size)) != hashes["A"]


def test_sigreg_separates_gaussian_from_collapse():
    torch.manual_seed(0)
    dirs = t.sigreg_directions(32, 1, 0)
    gauss = t.sigreg(torch.randn(512, 32), dirs)
    collapsed = t.sigreg(torch.zeros(512, 32) + 0.3, dirs)
    assert float(gauss) < 5.0 and float(collapsed) > 20 * float(gauss)  # statistic is N x (squared ECF error)
    assert torch.equal(t.sigreg_directions(32, 1, 5), t.sigreg_directions(32, 1, 5))


def test_weighted_loss_normalisation():
    za, zb = torch.randn(4, 8), torch.randn(4, 8)
    dirs = t.sigreg_directions(8, 1, 0)
    _l1, p1, _ = t.jepa_loss(za, zb, torch.ones(4), dirs)
    _l2, p2, _ = t.jepa_loss(za, zb, torch.full((4,), 0.3), dirs)
    assert torch.allclose(p1, p2)  # uniform weights do not change the scale of the prediction term


def test_resume_is_bit_exact(tmp_path):
    d = synth_data()
    cpu = torch.device("cpu")
    straight = t.train_run("A", 1, d, TINY, 6, tmp_path / "s", cpu, log=lambda *_: None)
    # interrupted run: the guard fires at step 5, after the step-4 checkpoint; then resume from that checkpoint
    crash_dir = tmp_path / "c"

    class Stop(Exception):
        pass

    def guard():
        raise Stop

    with pytest.raises(Stop):
        t.train_run("A", 1, d, t.Cfg(**{**t.asdict(TINY), "vram_check_every": 5}), 6, crash_dir, cpu, guard,
                    log=lambda *_: None)
    assert torch.load(crash_dir / "last.pt", weights_only=False)["step"] == 4
    resumed = t.train_run("A", 1, d, TINY, 6, crash_dir, cpu, log=lambda *_: None)
    assert resumed["resumed_from"] == 4 and resumed["tokens_total"] == straight["tokens_total"]
    a = torch.load(tmp_path / "s" / "cand_00006.pt")
    b = torch.load(crash_dir / "cand_00006.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_grad_checkpoint_gives_the_same_gradients():
    d = synth_data()
    x, keep = t.collate([d.ids[i] for i in d.split_pos["train"][:6]])
    grads = []
    for ck in (False, True):
        m = t.build_model(1, t.replace(TINY, dropout=0.0, grad_checkpoint=ck), d.vocab_size)
        m.train()
        m(x, keep).square().sum().backward()
        grads.append(torch.cat([p.grad.flatten() for p in m.parameters()]))
    assert torch.allclose(grads[0], grads[1], atol=1e-6)


def test_candidates_and_lr_schedule():
    assert t.candidate_steps(1500) == [375, 750, 1125, 1500]
    assert t.lr_factor(0, 1000) == pytest.approx(0.01) and t.lr_factor(99, 1000) == pytest.approx(1.0)
    assert t.lr_factor(999, 1000) < 1e-4


# --------------------------------------------------------------------------- A2 step rule
@pytest.mark.parametrize("sec_per_step,expected", [
    (0.5, 1500),                     # 9 x 1500 x 0.5 = 1.875 h fits
    (0.8, 1500),                     # 3.0 h exactly fits
    (0.81, 1400),                    # just over -> next multiple of 100
    (1.2, 1000),                     # 3.0 h exactly at the floor
    (1.21, None),                    # below the floor -> NOT RUN
])
def test_step_reduction_rule(sec_per_step, expected):
    steps, table = t.choose_steps(sec_per_step, 0.0, t.REAL)
    assert steps == expected
    assert all(r["steps"] <= 1500 and r["steps"] % 100 == 0 for r in table)


def test_step_rule_counts_evaluation_time():
    assert t.choose_steps(0.8, 0.0, t.REAL)[0] == 1500
    assert t.choose_steps(0.8, 60.0, t.REAL)[0] == 1400


# --------------------------------------------------------------------------- metrics
def test_retrieval_metrics_on_known_geometry():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(5, 16)) * 10
    classes = [f"c{i}" for i in range(5) for _ in range(4)]
    emb = np.repeat(centers, 4, axis=0) + rng.normal(size=(20, 16)) * 0.01
    r = t.retrieval_per_class(emb, classes)
    assert all(d["r1"] == 1.0 and d["mrr"] == 1.0 for d in r.values())
    shuffled = t.retrieval_per_class(rng.normal(size=(20, 16)), classes)
    assert t.macro(shuffled, "r1") < 0.6


def test_procrustes_recovers_rotation_for_h3():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 12))
    q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    w = t.procrustes(x, x @ q)
    assert np.allclose(w, q, atol=1e-8)
    keys = [(f"c{i // 2}", i % 2) for i in range(20)]
    xq = rng.normal(size=(20, 12))
    h3 = t.h3_per_class(xq, keys, xq @ q, keys, w)
    assert all(d["h3_circuit"] == 1.0 for d in h3.values())


def test_rankme_bounds():
    rng = np.random.default_rng(2)
    assert t.rankme(rng.normal(size=(500, 32))) > 25
    assert t.rankme(np.outer(rng.normal(size=500), rng.normal(size=32))) < 1.5


def test_nuisance_labels():
    q = {"lang": "qasm", "prov": "ibm-O2", "text": 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg wires[2];\ncx wires[0], wires[1];'}
    p = {"lang": "python", "prov": "id_hzh", "text": "from math import pi\nc = QuantumCircuit(2)\nc.h(0)"}
    assert t.gate_set_label(q) == "ibm" and t.gate_set_label(p) == "native"
    assert t.gate_set_label({"prov": "u_cz-O0"}) == "u_cz" and t.gate_set_label({"prov": "rot_cx-O1"}) == "rot_cx"
    assert t.style_label(q) == "qasm|wires|' '|nl" and t.style_label(p) == "python|c"


def test_linear_probe_learns_separable_labels():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 8))
    y = ["a" if v > 0 else "b" for v in x[:, 0]]
    r = t.linear_probe(x[:150], y[:150], x[150:], y[150:])
    assert r["accuracy"] > 0.9


# --------------------------------------------------------------------------- statistics, gates, verdicts
def _gates(ab, ac, signs=(0.1, 0.1, 0.1), ra=30.0, rb=30.0, lo=0.01):
    stats = {"r1": {"A_minus_B": {"mean": ab, "ci95": [lo, ab + 0.1]}, "A_minus_C": {"mean": ac, "ci95": [lo, ac + 0.1]}}}
    per_seed = {"A": {s: 0.5 for s in (1, 2, 3)}, "B": {s: 0.5 - d for s, d in zip((1, 2, 3), signs)}}
    return t.gates(stats, per_seed, {"A": ra, "B": rb})


def test_verdict_table():
    assert t.verdict(True, True, _gates(0.12, 0.06)) == "MET"
    assert t.verdict(True, True, _gates(0.09, 0.06)) == "NOT_MET"           # G1 margin
    assert t.verdict(True, True, _gates(0.12, 0.04)) == "NOT_MET"           # G2 margin
    assert t.verdict(True, True, _gates(0.12, 0.06, lo=-0.01)) == "NOT_MET"  # CI lower bound <= 0
    assert t.verdict(True, True, _gates(0.12, 0.06, signs=(0.2, 0.2, -0.01))) == "INCONCLUSIVE"  # G4
    assert t.verdict(True, True, _gates(0.12, 0.06, ra=10.0, rb=30.0)) == "INCONCLUSIVE"          # G3
    assert t.verdict(True, False, _gates(0.12, 0.06)) == "NOT_RUN"          # X3-0 baseline missing
    assert t.verdict(False, True, _gates(0.12, 0.06)) == "NOT_RUN"          # G0' fails


def test_bootstrap_is_paired_and_class_level():
    rng = np.random.default_rng(4)
    b = rng.uniform(size=100)
    out = t.bootstrap({"A": b + 0.2, "B": b, "C": b + 0.2}, 2000)
    assert out["A_minus_B"]["mean"] == pytest.approx(0.2)
    assert out["A_minus_B"]["ci95"][0] == pytest.approx(0.2) == out["A_minus_B"]["ci95"][1]  # paired: no spread
    assert out["A_minus_C"]["ci95"] == pytest.approx([0.0, 0.0])
    assert out["arm_B"]["ci95"][0] < out["arm_B"]["mean"] < out["arm_B"]["ci95"][1]


# --------------------------------------------------------------------------- preconditions and orchestration
def _args(tmp_path, data_dir, smoke=False, receipt=None):
    return Namespace(data=str(data_dir), tokenizer=str(data_dir / "tok.json"), out=str(tmp_path / "out"),
                     repo=str(tmp_path / "repo"), g0prime_receipt=str(tmp_path / "repo" / "g0p.json"),
                     receipt=receipt, lease="/nonexistent", device="cpu", smoke=smoke, threads=1)


def _write_synth_export(d: Path):
    d.mkdir(parents=True)
    views = synth_views(classes=3)
    for name, rows in (("views.jsonl", views), ("arm_c_pairs.jsonl", synth_pairs(views)),
                       ("classes.jsonl", [{"class_id": c} for c in sorted({v["class_id"] for v in views})])):
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "tok.json").write_text("{}")


def test_missing_x3_0_baseline_is_not_run_before_any_training(tmp_path):
    _write_synth_export(tmp_path / "data")
    (tmp_path / "repo" / "artifacts" / "experiments").mkdir(parents=True)
    out_receipt = tmp_path / "repo" / "artifacts" / "experiments" / "E_JEPAX3_GOODVIEWS_X3_2_test.json"
    run = t.Run(_args(tmp_path, tmp_path / "data", receipt=str(out_receipt)), TINY, smoke=False)

    def no_tokenize(_texts):
        raise AssertionError("data must not even be loaded when X3-0 is missing")
    r = run.execute(no_tokenize, "cpu")
    assert r["verdict"] == "NOT_RUN" and "X3-0" in r["reason"]
    assert json.loads(out_receipt.read_text())["verdict"] == "NOT_RUN"
    assert not list((tmp_path / "out").glob("A1"))


@pytest.mark.parametrize("content", ['{"partial": true, "per_seed": [{"seed": 1}]}', '{"verdict": "NOT_RUN"}', "{}", "[]", '{"half": '])
def test_incomplete_x3_0_receipt_does_not_count(tmp_path, content):
    """Regression (2026-12-22): a per-seed partial X3-0 receipt must not satisfy the precondition."""
    exp = tmp_path / "artifacts" / "experiments"
    exp.mkdir(parents=True)
    (exp / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json").write_text(content)
    assert t.check_x3_0(tmp_path)["pass"] is False
    (exp / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json").write_text(json.dumps({"verdict": "BASELINE_RECORDED", "per_seed": [1, 2, 3, 4, 5]}))
    assert t.check_x3_0(tmp_path)["pass"] is True


def test_default_device_has_an_index():
    """torch.cuda.set_per_process_memory_fraction rejects torch.device("cuda") without an index (crash of 2026-12-22 14:06 UTC)."""
    src = Path(t.__file__).read_text()
    assert 'ap.add_argument("--device", default="cuda:0")' in src


def test_real_mode_refuses_cpu_and_failing_g0prime(tmp_path):
    _write_synth_export(tmp_path / "data")
    exp = tmp_path / "repo" / "artifacts" / "experiments"
    exp.mkdir(parents=True)
    (exp / "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-21.json").write_text(json.dumps({"verdict": "BASELINE_RECORDED", "per_seed": []}))
    run = t.Run(_args(tmp_path, tmp_path / "data"), TINY, smoke=False)
    r = run.execute(fake_tok, "cpu")  # no G0' receipt in the fake repo
    assert r["verdict"] == "NOT_RUN" and "G0'" in r["reason"]


def test_smoke_end_to_end_and_test_scored_once(tmp_path):
    _write_synth_export(tmp_path / "data")
    (tmp_path / "repo" / "artifacts" / "experiments").mkdir(parents=True)
    a = _args(tmp_path, tmp_path / "data", smoke=True, receipt=str(tmp_path / "must_not_exist.json"))
    run = t.Run(a, TINY, smoke=True)
    # the synthetic world is too small for the real smoke subset; use it whole
    orig = t.smoke_subset
    t.smoke_subset = lambda views, pairs: views
    try:
        r = run.execute(fake_tok, "cpu")
    finally:
        t.smoke_subset = orig
    assert r["mode"] == "SMOKE, not a result" and r["verdict"].startswith("SMOKE_")
    assert not (tmp_path / "must_not_exist.json").exists()
    assert set(r["results"]["gates"]) == {"G1", "G2", "G3", "G4"}
    assert r["same_init_per_seed"] and r["timing_probe"]["chosen_steps"] == TINY.steps_nominal
    out = Path(a.out) / "smoke"
    assert json.loads((out / "receipt_pre_training.json").read_text())["steps"] == TINY.steps_nominal
    first = (out / "test_scores.json").read_text()
    run2 = t.Run(a, TINY, smoke=True)
    val = json.loads((out / "val_selection.json").read_text())
    runs = r["training"]
    again = run2.test(None, runs, val, torch.device("cpu"))   # stored scores, no re-scoring (data=None proves it)
    assert json.dumps(again, sort_keys=True) == json.dumps(json.loads(first), sort_keys=True)
    with pytest.raises(t.Abort):                               # another frozen selection may not be scored on test
        run2.test(None, runs, dict(val, freeze_sha256="0" * 64), torch.device("cpu"))


# --------------------------------------------------------------------------- real data (skipped when absent)
needs_real = pytest.mark.skipif(not (DATA / "views.jsonl").exists() or not TOKENIZERS or not G0P.exists(),
                                reason="X3-1 export, tokenizer or G0' receipt not on this machine")


@pytest.fixture(scope="module")
def real():
    pytest.importorskip("tokenizers")
    views = t.read_jsonl(DATA / "views.jsonl")
    raw = t.tokenize_qwen(TOKENIZERS[0], [v["text"] for v in views])
    return views, raw, t.read_jsonl(DATA / "arm_c_pairs.jsonl")


@needs_real
def test_real_filter_reproduces_g0prime_receipt(real):
    views, raw, pairs = real
    d = t.prepare_data(views, raw, pairs, smoke=False)
    g = t.check_g0prime(G0P, DATA / "views.jsonl", TOKENIZERS[0], d.report["filter"])
    assert g["pass"] and g["views_sha256_match"] and g["tokenizer_sha256_match"] and g["split_counts_match"]
    assert d.report["filter"]["test_family_dropped"] == ["stabilizer-2-v7"]
    assert d.report["used"]["val"]["classes"] >= t.MIN_EVAL_CLASSES and d.report["used"]["test"]["classes"] >= t.MIN_EVAL_CLASSES
    assert d.report["arm_c"]["pairs_kept"] > 0
    # a filter that forgets the A4 rule no longer matches the receipt (negative control of the check itself)
    bad = dict(d.report["filter"], test_family_dropped=[])
    assert not t.check_g0prime(G0P, DATA / "views.jsonl", TOKENIZERS[0], bad)["pass"]


@needs_real
def test_real_arm_c_positives_are_not_oracle_equivalent(real):
    pytest.importorskip("qiskit")
    pytest.importorskip("stim")
    spec = importlib.util.spec_from_file_location("x31", ROOT / "scripts" / "jepax3_x31_goodviews.py")
    x31 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(x31)
    views, raw, pairs = real
    d = t.prepare_data(views, raw, pairs, smoke=False)

    def u(v):
        return x31.unitary(x31.parse_rendering(v["lang"], v["text"]))
    rng = np.random.default_rng(0)
    for k in rng.choice(len(d.arm_c), size=40, replace=False):
        va, vb = (d.views[i] for i in d.arm_c[k])
        assert (va["n"], va["gate_count"], va["depth"]) == (vb["n"], vb["gate_count"], vb["depth"])
        assert not x31.equivalent(u(va), u(vb))
    # positive control: the same oracle accepts arm A same-class positives
    a, b, w = t.PairSampler("A", d, 1, 64).batch(0)
    key = {d.ids[i].tobytes(): d.views[i] for i in d.split_pos["train"]}
    same = [(key[x.tobytes()], key[y.tobytes()]) for x, y, wt in zip(a, b, w) if wt == t.SAME_CLASS_WEIGHT][:15]
    assert same and all(x31.equivalent(u(p), u(q)) for p, q in same)
