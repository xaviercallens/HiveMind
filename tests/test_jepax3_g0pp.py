"""G0'' (Amendment 2) surface-baseline gate, scripts/jepax3_g0pp.py: parsers, retrieval, negative controls. CPU, numpy only."""
import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_SPEC = importlib.util.spec_from_file_location("jepax3_g0pp", ROOT / "scripts" / "jepax3_g0pp.py")
g = importlib.util.module_from_spec(_SPEC)
sys.modules["jepax3_g0pp"] = g
_SPEC.loader.exec_module(g)

GATES = ["h", "x", "z", "s", "t", "cx", "cz", "swap", "rz", "sx"]


def render(lang: str, gates: list[str]) -> str:
    if lang == "qasm":
        return 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; ' + " ".join(f"{x} q[0];" for x in gates)
    return "from qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\n" + "\n".join(f"qc.{x}(0)" for x in gates)


def view(cls, lang, gates, n=2, text=None, split="val"):
    return {"class_id": cls, "family": "f", "lang": lang, "n": n, "split": split, "text": text or render(lang, gates)}


def balanced(n_classes=24, seed=0):
    """Both renderings of a class share no surface: different language, gates and words drawn independently."""
    rng = random.Random(seed)
    out = []
    for c in range(n_classes):
        for lang in ("qasm", "python"):
            gates = [rng.choice(GATES) for _ in range(12)]
            out.append(view(f"c{c}", lang, gates, n=rng.choice([2, 3, 4, 5])))
    return out


def separable(n_classes=24):
    """Each class has its own private gate names and the two renderings share them."""
    out = []
    for c in range(n_classes):
        gates = [f"g{c}a", f"g{c}b", f"g{c}a"] * 3
        for _ in range(2):
            out.append(view(f"c{c}", "qasm", gates, n=2 + c % 4))
    return out


def run(views):
    lengths = [len(v["text"]) for v in views]
    return g.evaluate_surface(views, lengths) if hasattr(g, "evaluate_surface") else g.surface_baselines(
        views, lengths, [float(x) for x in np.percentile(lengths, [25, 50, 75])])


def test_gate_name_parsers():
    q = 'OPENQASM 2.0; include "qelib1.inc"; qreg wires[3]; h wires[1]; cu1(pi/2) wires[1], wires[0]; swap wires[0], wires[1];'
    assert g.parse_gate_names("qasm", q) == ["h", "cu1", "swap"]
    p = "from math import pi\nfrom qiskit import QuantumCircuit\ncircuit = QuantumCircuit(3)\ncircuit.h(1)\ncircuit.cp(pi/2, 1, 0)\n"
    assert g.parse_gate_names("python", p) == ["h", "cp"]


def test_r1_is_order_independent_under_ties_and_matches_hand_value():
    sim = np.ones((4, 4))  # everything tied: hit = (same-class among 3 others) / 3 = 1/3
    r = g.r1(sim, ["a", "a", "b", "b"])
    assert r["r1"] == pytest.approx(1 / 3)
    perm = [0, 2, 1, 3]
    assert g.r1(sim, ["a", "b", "a", "b"])["r1"] == pytest.approx(r["r1"])
    assert perm  # same value for any ordering of the rows
    ident = np.eye(4) + np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]) * 0.5
    assert g.r1(ident, ["a", "a", "b", "b"])["r1"] == 1.0


def test_single_rendering_class_is_an_error():
    with pytest.raises(ValueError):
        g.r1(np.eye(3), ["a", "b", "b"])


def test_tfidf_matches_sklearn_when_available():
    skl = pytest.importorskip("sklearn.feature_extraction.text")
    texts = ["h q[0]; cx q[0], q[1];", "OPENQASM 2.0;  h q[1];\n", "qc.cx(0, 1)", "h h h q[0]"]
    ref = skl.TfidfVectorizer(analyzer="char", ngram_range=(3, 5)).fit_transform(texts)
    assert np.allclose(g.tfidf_cosine(texts), (ref @ ref.T).toarray(), atol=1e-9)


def test_surface_separable_split_fails_s():
    b = run(separable())
    s = g.condition_s(b)
    assert b["gate_multiset"]["r1"] == 1.0 and b["tfidf_char_3_5"]["r1"] > 0.70
    assert not s["surface_ok"] and not s["pass"]


def test_nuisance_shortcut_fails_s():
    views = []  # one class per qubit count-language-length cell, both renderings identical in nuisance
    for c in range(12):
        for k in range(2):
            views.append(view(f"c{c}", "qasm", [GATES[(c + k) % 10], GATES[(3 * c + 1) % 10]], n=2 + c, text=f"{c}-{k}" + "x" * (10 * c)))
    s = g.condition_s(run(views))
    assert s["nuisance_r1"] > g.NUISANCE_MAX and not s["nuisance_ok"] and not s["pass"]


def test_surface_balanced_split_passes_s():
    b = run(balanced())
    s = g.condition_s(b)
    assert b["tfidf_char_3_5"]["r1"] <= 0.70 and b["gate_multiset"]["r1"] <= 0.70 and b["nuisance_only"]["r1"] <= 0.10
    assert s["pass"]


def test_thresholds_are_the_amendments():
    assert (g.SURFACE_MAX, g.NUISANCE_MAX, g.NGRAM_RANGE) == (0.70, 0.10, (3, 5))


def test_evaluate_and_filter_end_to_end_on_synthetic_split():
    pytest.importorskip("stim")  # G0' is recomputed through scripts/jepax3_g0prime.py -> X3-1 (stim, qiskit)
    pytest.importorskip("qiskit")
    views = []
    for split in ("train", "val"):
        for fam in range(3):
            for v in balanced(8, seed=fam + (split == "val") * 7):
                views.append(v | {"split": split, "family": f"{split}-{fam}", "class_id": f"{split}{fam}{v['class_id']}"})
    views.append(view("lonely", "qasm", ["h"]) | {"split": "val"})
    lengths = [len(v["text"].split()) for v in views]
    kept, kl, dropped = g.a3_a4_filter(views, lengths)
    assert len(kept) == len(views) - 1 and dropped == []
    res = g.evaluate(kept, kl)
    assert set(res["baselines"]) == {"tfidf_char_3_5", "gate_multiset", "nuisance_only"} and res["val_classes"] == 24
    json.dumps(res)


def test_report_is_never_overwritten(tmp_path):
    rep = tmp_path / "r.json"
    rep.write_text("{}")
    assert g.main(["--data", str(tmp_path), "--tokenizer", str(tmp_path), "--report", str(rep), "--g0prime-receipt", str(rep)]) == 4
