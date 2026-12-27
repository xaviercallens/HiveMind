# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Trial X3R-2 (docs/E_JEPAX3_X3R2_GATE_ENCODER_PREREGISTRATION.md): parsing, sampling, seal, gates, and one small run on CPU."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import jepax3_x3r2 as m

QASM = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nu3(pi/2,0,-pi) q[1];\ncx q[1],q[0];\nccx q[0],q[1],q[2];\n'
PYTHON = "qc = QuantumCircuit(3)\nqc.u(pi/2, 0, -pi, 1)\nqc.cx(1, 0)\nqc.ccx(0, 1, 2)\n"


def _text(gates: list[tuple[str, float | None, tuple[int, ...]]], n: int) -> str:
    return f"OPENQASM 2.0;\nqreg q[{n}];\n" + "".join(f"{g}{'' if x is None else f'({x})'} {','.join(f'q[{i}]' for i in q)};\n" for g, x, q in gates)


def _views(variants: range | tuple[int, ...], families: int = 3, classes: int = 4) -> list[dict]:
    """Toy circuits: two ways to write each class with disjoint gate sets. The class is told by its interactions and its angle."""
    out = []
    for x in variants:
        for f in range(families):
            rng = np.random.default_rng([x, f])
            n = 3
            core = [tuple(int(i) for i in rng.permutation(n)[:2]) for _ in range(4)]
            for c in range(classes):
                angle, family = round(0.3 + 0.5 * c + 0.01 * x, 3), f"kind{f}-{n}-v{x}"
                for prov, one, two in (("ibm", "rz", "cx"), ("u_cz", "u1", "cz"), ("ibm2", "rz", "cx")):
                    gates = [(two, None, q) for q in core] + [(one, angle, (c % n,))] * (2 if prov == "ibm2" else 1)
                    text = _text(gates, n)
                    out.append({"class_id": f"{family}-c{c:02d}", "family": family, "n": n, "prov": prov, "lang": "qasm", "text": text, "circuit": len(out),
                                "depth": len(gates), "gate_count": len(gates), "tokens": 40 + len(gates), "split": "", "gates": m.gates_with_angles("qasm", text)})
    where = {x: s for s, xs in m.VARIANTS.items() for x in xs}
    for v in out:
        v["split"] = where[m.variant(v)]
    return out


# ------------------------------------------------------------------------------------------- circuits
def test_both_languages_give_the_same_gates() -> None:
    a, b = m.gates_with_angles("qasm", QASM), m.gates_with_angles("python", PYTHON)
    assert a == b == [("u", [math.pi / 2, 0.0, -math.pi], (1,)), ("cx", [], (1, 0)), ("ccx", [], (0, 1, 2))]


@pytest.mark.parametrize("bad", ["__import__('os')", "x", "", "1;2", "2**3", "pi.real", "(1).real", "True", "1/0", "[1]", "-pi if 1 else 2", "a+1"])
def test_only_numbers_are_accepted_as_angles(bad: str) -> None:
    with pytest.raises(m.Abort):
        m.angle(bad)


@pytest.mark.parametrize("text, value", [("pi/2", math.pi / 2), ("-3*pi/4", -3 * math.pi / 4), ("0.5", 0.5), ("math.pi", math.pi), ("np.pi/8", math.pi / 8),
                                         ("1.2e-3", 0.0012), ("-(pi)", -math.pi), ("pi/2 + pi/4 - 0.1", 0.75 * math.pi - 0.1), (" 7 ", 7.0)])
def test_angles(text: str, value: float) -> None:
    assert m.angle(text) == pytest.approx(value)


def test_the_encoder_gets_neither_text_nor_provenance() -> None:
    v = _views((0,))[:1]
    codec = m.Codec.fit(v, v)
    d, a = codec.encode(v)
    other = codec.encode([dict(v[0], text="something else", prov="x", lang="python", tokens=9, depth=1)])
    assert (d == other[0]).all() and (a == other[1]).all()
    assert d[0, 0, 1] == 5 + 3 and d[0, 1, 1:3].tolist() == [q + 1 for q in v[0]["gates"][0][2]]


def test_a_gate_unknown_to_train_is_refused() -> None:
    v = _views((0,))
    with pytest.raises(m.Abort):
        m.Codec.fit([x for x in v if x["prov"] != "u_cz"], v)


def test_relabelling_moves_qubits_only() -> None:
    t = m.relabelling(np.random.default_rng(3), 4)
    assert t[0] == 0 and sorted(t[1:5]) == [1, 2, 3, 4] and t[5:].tolist() == list(range(5, 11))


# ------------------------------------------------------------------------------------------- data
def test_splits_follow_the_core_variant_and_do_not_overlap() -> None:
    sets = [set(x) for x in m.VARIANTS.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    v = _views((0, 6, 9))
    kept = m.keep(v, [100] * len(v), ["kind0-3-v9"])
    assert {x["split"] for x in kept} == {"train", "val", "test"} and "kind0-3-v9" not in {x["family"] for x in kept}
    assert "kind1-3-v9" in {x["family"] for x in kept} and not m.keep(v, [513] * len(v), [])


def test_each_variant_is_its_own_gallery() -> None:
    v = _views((9, 10))
    pairs = m.designated(v)
    assert set(pairs) == {9, 10} and all(len(p) == 12 for p in pairs.values())
    sizes = []
    m.over_blocks(v, pairs, lambda block, ii, p: sizes.append((len(block), {m.variant(x) for x in block})) or {"r": {"per_class_r1": dict.fromkeys(p, 1.0)}})
    assert sizes == [(36, {9}), (36, {10})]


def test_edit_distance_and_merged_order() -> None:
    assert m.edit_distance((1, 2, 3), (1, 3)) == 1 and m.edit_distance((), (1, 2)) == 2 and m.edit_distance((1, 2), (1, 2)) == 0
    assert m.merged_order({"gates": [("cx", [], (1, 0)), ("h", [], (0,)), ("cx", [], (0, 1)), ("cx", [], (1, 2))]}) == ((0, 1), (1, 2))


# ------------------------------------------------------------------------------------------- arms
def test_partners_are_what_each_arm_promises() -> None:
    v = _views(range(6))
    a, b, c, tables = m.Batches(v, 1, True)(0)
    assert len(a) == 16 * 4  # 16 of the 18 families, 4 classes each
    for i, j, k in zip(a, b, c, strict=True):
        assert v[i]["class_id"] == v[j]["class_id"] != v[k]["class_id"] and v[i]["family"] == v[k]["family"]
        assert (v[j]["prov"], v[j]["lang"]) == (v[k]["prov"], v[k]["lang"])
    assert len({v[i]["class_id"] for i in a}) == len(a)
    by_family = {}
    for i, t in zip(a, tables, strict=True):
        assert by_family.setdefault(v[i]["family"], t.tolist()) == t.tolist()
    again = m.Batches(v, 1, False)(0)
    assert (again[0] == a).all() and (again[1] == b).all() and (again[3] == np.arange(11)).all()


def test_only_train_circuits_can_be_sampled() -> None:
    with pytest.raises(RuntimeError):
        m.Batches(_views((6,)), 1, False)


def test_a_class_of_the_row_is_never_its_negative() -> None:
    z = torch.eye(4)
    ca = torch.tensor([0, 1, 2, 3])
    low = m.contrastive(z, z, ca, ca)
    clash = m.contrastive(z, z[[0, 0, 2, 3]], ca, torch.tensor([0, 0, 2, 3]))  # row 0 meets its own class in column 1
    assert low < 1e-4
    logits = torch.nn.functional.normalize(z, dim=-1) @ z[[0, 0, 2, 3]].T / m.TEMPERATURE
    assert torch.isfinite(clash) and logits[0, 1] > 10  # unmasked, that column would cost row 0 about ln 2
    row0 = torch.nn.functional.cross_entropy(logits.masked_fill(torch.tensor([[False, True, False, False]] + [[False] * 4] * 3), -1e4)[:1], torch.tensor([0]))
    assert row0 < 1e-4


# ------------------------------------------------------------------------------------------- verdict
def _scores(value: float, families: int = 40, classes: int = 8, spread: float = 0.0) -> dict[str, float]:
    return {f"k-3-v{f}-c{c:02d}": value + spread * (1 if f % 2 else -1) for f in range(families) for c in range(classes)}


def _decide(a: list[float], c: float = 0.02, best: float = 0.13, spread: float = 0.0) -> dict:
    simple = {k: _scores(0.01) for k in m.SIMPLE} | {"B3_nuisance_only": _scores(0.9), "B5_interaction_multiset": _scores(best)}
    return m.decide({"A": {s: _scores(x, spread=spread) for s, x in zip((1, 2, 3), a, strict=True)}, "C": dict.fromkeys((1, 2, 3), _scores(c)), "J": dict.fromkeys((1, 2, 3), _scores(0.0))}, simple)


@pytest.mark.parametrize("a, c, spread, verdict", [
    ([0.17, 0.17, 0.17], 0.02, 0.0, "MET"), ([0.15, 0.15, 0.15], 0.02, 0.0, "NOT_MET"), ([0.10, 0.10, 0.10], 0.02, 0.0, "NOT_MET"),
    ([0.17, 0.17, 0.17], 0.165, 0.0, "NOT_MET"), ([0.30, 0.30, 0.12], 0.02, 0.0, "INCONCLUSIVE"), ([0.17, 0.17, 0.17], 0.02, 0.5, "NOT_MET")])
def test_verdict(a: list[float], c: float, spread: float, verdict: str) -> None:
    r = _decide(a, c, spread=spread)
    assert r["verdict"] == verdict and r["best_simple"] == "B5_interaction_multiset"


def test_the_interval_counts_families_not_classes() -> None:
    values = {f"k-3-v{f}-c{c:02d}": float(f % 2) for f in range(20) for c in range(50)}
    r = m.clustered(values)
    assert r["families"] == 20 and r["classes"] == 1000 and r["ci95"][1] - r["ci95"][0] > 0.3  # as classes it would be about 0.06


def test_methods_must_share_their_classes() -> None:
    with pytest.raises(m.Abort):
        m.minus({"a": 1.0}, {"b": 1.0})


@pytest.mark.parametrize("best, nuisance, families, overlap, ok", [(0.17, 0.01, 100, 0, True), (0.31, 0.01, 100, 0, False), (0.17, 0.11, 100, 0, False),
                                                                  (0.17, 0.01, 80, 0, False), (0.17, 0.01, 100, 1, False)])
def test_data_gate(best: float, nuisance: float, families: int, overlap: int, ok: bool) -> None:
    simple = {k: _scores(0.0) for k in m.SIMPLE} | {"B3_nuisance_only": _scores(nuisance), "B5_interaction_multiset": _scores(best)}
    assert m.data_gate(simple, {9: dict.fromkeys(_scores(0, families), (0, 1))}, overlap)["pass"] is ok


# ------------------------------------------------------------------------------------------- the whole path, small, on CPU
@pytest.fixture()
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(m, "CONFIGS", {"plain": {"dim": 32, "layers": 1, "relabel": False}, "relabel": {"dim": 32, "layers": 1, "relabel": True}})
    views = {"train": _views(range(6)), "val": _views((6,)), "test": _views((9, 10))}
    for s, v in views.items():
        (tmp_path / f"{s}.json").write_text(json.dumps({"views": v, "pairs": m.designated(v) if s != "train" else {}}))
    here = Path(m.__file__).resolve().parent
    monkeypatch.setattr(m, "PLAN", "scripts/jepax3_x3r2.py")
    (tmp_path / "prepare.json").write_text(json.dumps({"data_gate": {"pass": True}, "longest_circuit": 6, "bound": {
        "plan_sha256": m.tr.sha256_file(here / "jepax3_x3r2.py"), "code_sha256": {c: m.tr.sha256_file(here / c) for c in m.CODE},
        "data_sha256": {s: m.tr.sha256_file(tmp_path / f"{s}.json") for s in views}}}))
    return tmp_path


def _step(name: str, out: Path, steps: int = 60) -> int:
    return m.main([name, "--out", str(out), "--device", "cpu", "--steps", str(steps)])


def test_select_train_score(folder: Path) -> None:
    assert _step("select", folder) == 0 and _step("train", folder) == 0
    frozen = json.loads((folder / "freeze.json").read_text())
    assert set(frozen["runs"]) == {f"{a}{s}" for a in "ACJ" for s in (1, 2, 3)} and "test" not in json.dumps(frozen["runs"])
    assert _step("score", folder) == 0
    r = json.loads((folder / "result.json").read_text())
    assert r["verdict"] in ("MET", "NOT_MET", "INCONCLUSIVE") and r["A_minus_C"]["classes"] == 24 and r["A_minus_C"]["families"] == 6
    assert set(r["per_class"]["simple"]) == {*m.SIMPLE, "B3_nuisance_only"}
    with pytest.raises(m.Abort, match="already opened.*result.json"):  # once
        _step("score", folder)


def test_training_learns_the_toy_task(folder: Path) -> None:
    train, val = m.load(folder, "train")[0], m.load(folder, "val")
    codec = m.Codec.fit(train, train + val[0])
    model, _ = m.train_one("A", 1, {"dim": 64, "layers": 2, "relabel": True}, codec, train, torch.device("cpu"), 200, lambda: None, print)
    trained, untrained = (m.mean(m.encoder_scores(x, codec, *val, torch.device("cpu"))) for x in (model, m.build({"dim": 64, "layers": 2, "relabel": True}, codec, 1)))
    assert trained > untrained + 0.2


@pytest.mark.parametrize("name", ["test.json", "train.json"])
def test_changed_data_stops_every_step(folder: Path, name: str) -> None:
    (folder / name).write_text((folder / name).read_text() + " ")
    with pytest.raises(m.Abort):
        _step("select", folder)


def test_score_needs_an_unchanged_freeze(folder: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _step("score", folder)
    _step("select", folder, 2)
    _step("train", folder, 2)
    (folder / "A1.pt").write_bytes((folder / "A1.pt").read_bytes() + b"0")
    with pytest.raises(m.Abort):
        _step("score", folder)
    assert not (folder / "test_claim.json").exists()


def test_a_failed_data_gate_stops_the_trial(folder: Path) -> None:
    p = json.loads((folder / "prepare.json").read_text())
    p["data_gate"]["pass"] = False
    (folder / "prepare.json").write_text(json.dumps(p))
    with pytest.raises(m.Abort, match="NOT RUN"):
        _step("select", folder)


def test_a_gpu_step_needs_the_lease_and_a_time_limit(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        m.main(["select", "--out", str(tmp_path)])


# ------------------------------------------------------------------------------------------- the score step is run once, and only on a complete freeze
def test_a_crash_after_the_claim_is_not_followed_by_a_second_try(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _step("select", folder, 4)
    _step("train", folder, 4)
    real = m.decide
    monkeypatch.setattr(m, "decide", lambda *_: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        _step("score", folder)
    assert json.loads((folder / "score_error.json").read_text())["error"] == "RuntimeError: boom" and not (folder / "result.json").exists()
    monkeypatch.setattr(m, "decide", real)
    with pytest.raises(m.Abort, match="no result.json"):
        _step("score", folder)


def test_a_failure_before_the_claim_leaves_the_test_unopened(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _step("select", folder, 4)
    _step("train", folder, 4)
    monkeypatch.setattr(m, "simple_methods", lambda *_: (_ for _ in ()).throw(RuntimeError("preflight")))
    with pytest.raises(RuntimeError):
        _step("score", folder)
    assert not (folder / "test_claim.json").exists() and not (folder / "score_error.json").exists()


def test_a_partial_freeze_is_not_enough(folder: Path) -> None:
    _step("select", folder, 4)
    _step("train", folder, 4)
    frozen = json.loads((folder / "freeze.json").read_text())
    del frozen["runs"]["J3"]
    (folder / "freeze.json").write_text(json.dumps(frozen))
    with pytest.raises(m.Abort, match="freeze"):
        _step("score", folder)
    assert not (folder / "test_claim.json").exists()


def test_the_lease_ceiling_ends_a_part_before_the_deadline_asked_for(folder: Path) -> None:
    assert m.tr.LEASE_MAX_S - m.tr.LEASE_MARGIN_S < 2400  # on_gpu stops at the earlier of --until and this


def test_a_stopped_run_resumes_to_the_same_weights(folder: Path) -> None:
    train, val = m.load(folder, "train")[0], m.load(folder, "val")
    codec, cfg, cpu = m.Codec.fit(train, train + val[0]), {"dim": 32, "layers": 1, "relabel": True}, torch.device("cpu")
    whole, _ = m.train_one("A", 1, cfg, codec, train, cpu, 120, lambda: None, lambda s: None)
    ck, calls = folder / "x.ck.pt", []

    def stop_once() -> None:
        calls.append(1)
        if len(calls) == 2:  # at step 50
            raise m.Abort("window closed")
    with pytest.raises(m.Abort):
        m.train_one("A", 1, cfg, codec, train, cpu, 120, stop_once, lambda s: None, ck)
    assert ck.exists() and torch.load(ck, weights_only=True)["step"] == 50
    resumed, _ = m.train_one("A", 1, cfg, codec, train, cpu, 120, lambda: None, lambda s: None, ck)
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(whole.state_dict().values(), resumed.state_dict().values(), strict=True))
    with pytest.raises(m.Abort, match="other settings"):
        m.train_one("A", 2, cfg, codec, train, cpu, 120, lambda: None, lambda s: None, ck)
