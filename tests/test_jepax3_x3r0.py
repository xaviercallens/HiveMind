"""X3R-0 (draft E17-R pre-registration), scripts/jepax3_x3r0_surface_hard.py: parsers, designated pairs, per-query gallery. CPU, numpy."""
import importlib.util
import sys
from collections import Counter
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_SPEC = importlib.util.spec_from_file_location("jepax3_x3r0_surface_hard", ROOT / "scripts" / "jepax3_x3r0_surface_hard.py")
x = importlib.util.module_from_spec(_SPEC)
sys.modules["jepax3_x3r0_surface_hard"] = x
_SPEC.loader.exec_module(x)

QASM = 'OPENQASM 2.0; include "qelib1.inc"; qreg wires[3]; h wires[1]; cu1(pi/2) wires[1], wires[0]; u3(0, pi, -3*pi/4) wires[2]; ccx wires[0], wires[1], wires[2];'
PY = "from math import pi\nfrom qiskit import QuantumCircuit\nqc = QuantumCircuit(3)\nqc.h(1)\nqc.cp(pi/2, 1, 0)\nqc.u(0, pi, -3*pi/4, 2)\nqc.ccx(0, 1, 2)"


def test_canonical_multiset_identifies_qasm_and_python_spellings():
    assert x.canonical_multiset("qasm", QASM) == x.canonical_multiset("python", PY) == Counter({"h": 1, "cp": 1, "u": 1, "ccx": 1})
    assert x.literal_multiset("qasm", QASM) != x.literal_multiset("python", PY)


def test_gate_ops_parse_qubits_in_both_languages():
    want = [("h", (1,)), ("cp", (1, 0)), ("u", (2,)), ("ccx", (0, 1, 2))]
    assert x.gate_ops("qasm", QASM) == want
    assert x.gate_ops("python", PY) == want
    inter = x.interaction_multiset(3, want)
    assert inter[(0, 1)] == 1 and inter[(0, 1, 2)] == 1 and inter[("n", 3)] == 1


def _views(spec):
    """spec: list of (class_id, tokens); circuit index = position."""
    return [{"class_id": c, "family": "f", "circuit": k, "lang": "qasm", "tokens": t} for k, (c, t) in enumerate(spec)]


def test_designated_pair_respects_cosine_cap_and_prefers_close_length():
    views = _views([("a", 100), ("a", 100), ("a", 110), ("a", 300)])
    gm = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)  # 0-1 identical (cos 1), 0/1 vs 2/3 disjoint (cos 0)
    pairs = x.designated_pairs(views, gm, [0, 1, 2, 3])
    i, j = pairs["a"]
    assert float(gm[i] @ gm[j]) <= x.POS_COS_MAX
    assert {views[i]["tokens"], views[j]["tokens"]} == {100, 110}  # smallest |log length ratio| among surface-hard pairs
    assert x.designated_pairs(_views([("b", 1), ("b", 1)]), np.array([[1.0, 0], [1.0, 0]]), [0, 1]) == {}


def test_gallery_excludes_own_class_non_partners_and_scores_ties_fairly():
    classes = ["a", "a", "a", "b", "b"]
    pairs = {"a": (0, 1), "b": (3, 4)}
    sim = np.eye(5)
    sim[0, 2] = sim[2, 0] = 0.99   # own-class twin of query 0: must be ignored, not count as hit or miss
    sim[0, 1] = sim[1, 0] = 0.5
    sim[3, 4] = sim[4, 3] = 0.5
    sim[0, 3] = sim[3, 0] = 0.5    # tie between partner 1 and other-class 3 for query 0
    r = x.surface_hard_retrieval(sim, classes, pairs)
    assert r["per_class_r1"]["a"] == pytest.approx((0.5 + 1.0) / 2)  # query 0: tie with 3 -> 1/2; query 1: clean hit
    assert r["per_class_r1"]["b"] == pytest.approx((0.5 + 1.0) / 2)  # query 3: tie with 0 -> 1/2; query 4: clean hit


def test_gate_multiset_baseline_fails_when_partners_are_disjoint_and_negatives_share_the_multiset():
    # every class: a 'ibm-like' rendering and a 'u_cz-like' rendering; other classes have identical multisets per basis
    rows, classes, pairs = [], [], {}
    for c in range(10):
        pairs[f"c{c}"] = (len(rows), len(rows) + 1)
        rows += [[3, 1, 0, 0], [0, 0, 2, 2]]
        classes += [f"c{c}"] * 2
    gm = x.vectorise([Counter(dict(enumerate(r))) for r in rows])
    r = x.surface_hard_retrieval(gm @ gm.T, classes, pairs)
    assert r["r1"] == 0.0
    # an oracle-like embedding (class one-hot) gets every query right
    emb = np.eye(10)[[int(c[1:]) for c in classes]]
    assert x.surface_hard_retrieval(emb @ emb.T, classes, pairs)["r1"] == 1.0
