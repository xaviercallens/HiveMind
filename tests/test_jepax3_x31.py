"""E17 phase X3-1: oracle controls, views, splits, arm C and gate G0 (scripts/jepax3_x31_goodviews.py)."""
import importlib.util
import math
import random
from pathlib import Path

import pytest

# Not project dependencies: the module is exercised in a dedicated venv and skipped elsewhere.
np = pytest.importorskip("numpy")
pytest.importorskip("qiskit")
stim = pytest.importorskip("stim")

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "jepax3_x31_goodviews.py"
_SPEC = importlib.util.spec_from_file_location("jepax3_x31_goodviews", _PATH)
x = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(x)

g = x.gate
BASE = [g("h", 0), g("cx", 0, 1), g("s", 1), g("cz", 1, 2), g("h", 2)]


def U(gates, n=3):
    return x.unitary(x.to_qiskit(n, gates))


def test_oracle_accepts_global_phase_and_identities():
    u = U(BASE)
    assert x.equivalent(u, np.exp(0.7j) * u)
    for rewrite in (x.rewrite_hzh, x.rewrite_two_qubit, x.rewrite_reorder):
        src = BASE + [g("x", 0), g("z", 1), g("swap", 0, 2)]
        assert x.equivalent(U(src), U(rewrite(src)))


@pytest.mark.parametrize("wrong", [
    BASE + [g("x", 0)],                                   # one extra gate
    BASE + [g("z", 2)],                                   # a sign flip
    BASE + [g("rz", 0, p=(1e-6,))],                       # tiny rotation, above the 1e-9 tolerance
    BASE[:-1],                                            # one gate removed
    [(n, p, tuple({0: 1, 1: 0, 2: 2}[q] for q in qs)) for n, p, qs in BASE],  # qubit relabel
])
def test_oracle_negative_controls(wrong):
    assert not x.equivalent(U(BASE), U(wrong))


def test_stim_negative_control_and_agreement_with_dense():
    assert x.stim_tableau(3, BASE) == x.stim_tableau(3, x.rewrite_two_qubit(BASE))
    assert x.stim_tableau(3, BASE) != x.stim_tableau(3, BASE + [g("z", 2)])
    assert x.stim_tableau(3, [g("t", 0)]) is None
    rng = random.Random(1)
    names = ["h", "x", "y", "z", "s", "sdg", "sx"]
    for _ in range(150):
        a, b = ([g(rng.choice(names), 0) for _ in range(3)] for _ in range(2))
        assert (x.stim_tableau(1, a) == x.stim_tableau(1, b)) == x.equivalent(U(a, 1), U(b, 1))


def test_stim_parameterised_gate_map_matches_dense():
    quarter = [k * math.pi / 2 for k in range(4)]
    for theta in quarter:
        for phi in quarter:
            for name, params in (("u", (theta, phi, math.pi / 2)), ("rx", (theta,)), ("ry", (phi,))):
                qc = x.to_qiskit(1, [(name, params, (0,))])
                expected = stim.Tableau.from_unitary_matrix(x.unitary(qc), endian="little")
                assert x.stim_tableau(1, [(name, params, (0,))]) == expected


def test_renderings_round_trip():
    gates = BASE + [g("rz", 0, p=(0.1234,)), g("cp", 0, 1, p=(-math.pi / 4,)), g("u", 2, p=(1.0, math.pi, -0.5))]
    for seed in range(8):
        for lang, render in (("qasm", x.render_qasm), ("python", x.render_python)):
            text = render(3, gates, random.Random(seed))
            assert x.equivalent(U(gates), x.unitary(x.parse_rendering(lang, text))), text


def test_python_parser_refuses_other_code():
    with pytest.raises(ValueError):
        x.parse_python("qc = QuantumCircuit(1)\nqc.rz(__import__('os'), 0)")


def test_wrong_view_is_dropped_not_repaired():
    good = {"lang": "python", "prov": "good", "text": x.render_python(3, BASE, random.Random(0))}
    bad = {"lang": "qasm", "prov": "bad", "text": x.render_qasm(3, BASE + [g("x", 1)], random.Random(0))}
    kept, stats = x.verify_renderings(3, U(BASE), [good, bad], True, BASE)
    assert [v["prov"] for v in kept] == ["good"]
    assert stats["dropped_oracle"] == 1 and stats["dropped_oracle:bad"] == 1


def test_laplacian_components_give_zero_eigenvalues():
    report = x.spectrum_report({"a": ["c1", "c1", "c2"], "b": ["c3", "c3"]}, k=2)
    assert report["zero_eigenvalue_multiplicity"] == 2 == report["components"]
    assert report["mu_1_to_20_ascending"][2] > 0.5


def test_g0_cannot_pass_with_64_components():
    report = x.spectrum_report({f"f{i}": [f"c{i}a", f"c{i}a", f"c{i}b"] for i in range(x.MIN_COMPONENTS)})
    assert report["delta"] < 1e-12
    assert x.gate_g0(report) == {"delta_ok": False, "components_ok": True, "pass": False}


def test_small_run_end_to_end_is_deterministic_and_split(tmp_path):
    variants = {"train": (0,), "val": (1,), "test": (2,)}
    per_family = {"train": 3, "val": 2, "test": 2}
    first = x.run(tmp_path / "a", 7, 1, variants, per_family)
    second = x.run(tmp_path / "b", 7, 1, variants, per_family)
    assert first["data_sha256"] == second["data_sha256"]
    assert not any(first["split_text_overlap"].values())
    import json

    views = [json.loads(line) for line in (tmp_path / "a" / "views.jsonl").open()]
    families = {s: {v["family"] for v in views if v["split"] == s} for s in ("train", "val", "test")}
    assert not families["train"] & families["test"] and not families["train"] & families["val"]
    for line in (tmp_path / "a" / "arm_c_pairs.jsonl").open():
        pair = json.loads(line)
        a, b = views[pair["a"]], views[pair["b"]]
        assert a["class_id"] != b["class_id"] and a["split"] == b["split"] == "train"
        assert (a["n"], a["gate_count"], a["depth"]) == (b["n"], b["gate_count"], b["depth"])
        assert not x.equivalent(x.unitary(x.parse_rendering(a["lang"], a["text"])),
                                x.unitary(x.parse_rendering(b["lang"], b["text"])))
    assert first["g0"]["gate"]["pass"] is False
