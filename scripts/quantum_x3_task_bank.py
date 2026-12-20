# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""X3-0 held-out QuantumLM bank: 48 test tasks (16 Qiskit, 16 Stim, 16 QuTiP), each judged by the real library.

Used by the X3-0 re-baseline of docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md. Every task carries a passing
`reference_code` (positive control) and a near-miss `wrong_code` (negative control) that must fail on an assertion.
These tasks are for scoring only: do not put them in any training corpus.
"""

from __future__ import annotations

from pathlib import Path
import sys

_SCRIPTS = str(Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from quantumlm_oracle_verifier import QuantumBenchmarkTask  # noqa: E402

_QK = "import numpy as np\nfrom qiskit import QuantumCircuit\nfrom qiskit.quantum_info import Operator, Statevector\n"
_ST = "import numpy as np\nimport stim\n"
_QT = "import numpy as np\nimport qutip as qt\n"
_PRE = {"qiskit": _QK, "stim": _ST, "qutip": _QT}


def _task(lib: str, name: str, sig: str, desc: str, ref: str, wrong: str, harness: str) -> QuantumBenchmarkTask:
    """`ref` and `wrong` are function bodies; the library is imported inside the candidate, as a model would."""
    head = f"def {sig}:\n"
    imports = {
        "qiskit": "import numpy as np\nfrom qiskit import QuantumCircuit\n",
        "stim": "import stim\n",
        "qutip": "import numpy as np\nimport qutip as qt\n",
    }[lib]

    def _fn(body: str) -> str:
        return imports + head + "".join(f"    {line}\n" for line in body.split("\n"))

    return QuantumBenchmarkTask(
        task_id=f"qx3_{lib}_{name}",
        split="test",
        category=f"x3_{lib}",
        title=name.replace("_", " "),
        prompt=f"Write `{sig}` with {lib}: {desc}\n```python\n{head}",
        reference_code=_fn(ref),
        wrong_code=_fn(wrong),
        test_harness=_PRE[lib] + harness,
    )


def _state(fn: str, n: int, amps: str) -> str:
    """Harness: `fn()` prepares the state with the given little-endian amplitudes, up to global phase."""
    return (
        f"qc = {fn}()\nassert qc.num_qubits == {n}\n"
        f"v = np.zeros({2 ** n}, dtype=complex)\nfor i, a in {amps}:\n    v[i] = a\n"
        "v = v / np.linalg.norm(v)\nassert Statevector(qc).equiv(Statevector(v), atol=1e-6)\n"
    )


def _unitary(call: str, ref_lines: str, n: int, gates: str) -> str:
    """Harness: the circuit equals the reference unitary up to global phase and uses only the allowed gates."""
    return (
        f"qc = {call}\nassert qc.num_qubits == {n}\nassert set(qc.count_ops()) <= {gates}\n"
        f"ref = QuantumCircuit({n})\n{ref_lines}\nassert Operator(qc).equiv(Operator(ref), atol=1e-6)\n"
    )


_QISKIT = (
    _task("qiskit", "psi_plus", "psi_plus()", "return a 2-qubit QuantumCircuit preparing (|01> + |10>)/sqrt(2).",
          "qc = QuantumCircuit(2)\nqc.h(0)\nqc.x(1)\nqc.cx(0, 1)\nreturn qc",
          "qc = QuantumCircuit(2)\nqc.h(0)\nqc.cx(0, 1)\nreturn qc",
          _state("psi_plus", 2, "[(1, 1), (2, 1)]")),
    _task("qiskit", "w3_state", "w3_state()", "return a 3-qubit QuantumCircuit preparing the W state (|001>+|010>+|100>)/sqrt(3), without measurements.",
          "qc = QuantumCircuit(3)\nqc.ry(2 * np.arccos(1 / np.sqrt(3)), 0)\nqc.ch(0, 1)\nqc.cx(1, 2)\nqc.cx(0, 1)\nqc.x(0)\nreturn qc",
          "qc = QuantumCircuit(3)\nqc.h([0, 1, 2])\nreturn qc",
          _state("w3_state", 3, "[(1, 1), (2, 1), (4, 1)]")),
    _task("qiskit", "plus_i", "plus_i()", "return a 1-qubit QuantumCircuit preparing (|0> + i|1>)/sqrt(2).",
          "qc = QuantumCircuit(1)\nqc.h(0)\nqc.s(0)\nreturn qc",
          "qc = QuantumCircuit(1)\nqc.h(0)\nqc.sdg(0)\nreturn qc",
          _state("plus_i", 1, "[(0, 1), (1, 1j)]")),
    _task("qiskit", "anti_ghz", "anti_ghz()", "return a 3-qubit QuantumCircuit preparing (|010> + |101>)/sqrt(2) (qubit 0 rightmost).",
          "qc = QuantumCircuit(3)\nqc.h(0)\nqc.cx(0, 1)\nqc.cx(0, 2)\nqc.x(1)\nreturn qc",
          "qc = QuantumCircuit(3)\nqc.h(0)\nqc.cx(0, 1)\nqc.cx(0, 2)\nqc.x(0)\nreturn qc",
          _state("anti_ghz", 3, "[(2, 1), (5, 1)]")),
    _task("qiskit", "cx_reversed", "cx_reversed()", "return a 2-qubit circuit equal to cx(control=1, target=0) using only h gates and cx(0, 1).",
          "qc = QuantumCircuit(2)\nqc.h([0, 1])\nqc.cx(0, 1)\nqc.h([0, 1])\nreturn qc",
          "qc = QuantumCircuit(2)\nqc.cx(0, 1)\nreturn qc",
          _unitary("cx_reversed()", "ref.cx(1, 0)", 2, "{'h', 'cx'}")
          + "assert all([qc.find_bit(q).index for q in i.qubits] == [0, 1] for i in qc.data if i.operation.name == 'cx')\n"),
    _task("qiskit", "swap_from_cz", "swap_from_cz()", "return a 2-qubit circuit equal to SWAP using only h and cz gates.",
          "qc = QuantumCircuit(2)\nfor t in (1, 0, 1):\n    qc.h(t)\n    qc.cz(0, 1)\n    qc.h(t)\nreturn qc",
          "qc = QuantumCircuit(2)\nfor t in (1, 0):\n    qc.h(t)\n    qc.cz(0, 1)\n    qc.h(t)\nreturn qc",
          _unitary("swap_from_cz()", "ref.swap(0, 1)", 2, "{'h', 'cz'}")),
    _task("qiskit", "toffoli_target0", "toffoli_target0()", "return a 3-qubit circuit flipping qubit 0 iff qubits 1 and 2 are both 1, using only h and ccz.",
          "qc = QuantumCircuit(3)\nqc.h(0)\nqc.ccz(1, 2, 0)\nqc.h(0)\nreturn qc",
          "qc = QuantumCircuit(3)\nqc.h(2)\nqc.ccz(0, 1, 2)\nqc.h(2)\nreturn qc",
          _unitary("toffoli_target0()", "ref.ccx(1, 2, 0)", 3, "{'h', 'ccz'}")),
    _task("qiskit", "z_from_s", "z_from_s()", "return a 1-qubit circuit equal to Z using only s gates.",
          "qc = QuantumCircuit(1)\nqc.s(0)\nqc.s(0)\nreturn qc",
          "qc = QuantumCircuit(1)\nqc.s(0)\nreturn qc",
          _unitary("z_from_s()", "ref.z(0)", 1, "{'s'}")),
    _task("qiskit", "x_from_h_s", "x_from_h_s()", "return a 1-qubit circuit equal to X using only h and s gates.",
          "qc = QuantumCircuit(1)\nqc.h(0)\nqc.s(0)\nqc.s(0)\nqc.h(0)\nreturn qc",
          "qc = QuantumCircuit(1)\nqc.h(0)\nqc.s(0)\nqc.h(0)\nreturn qc",
          _unitary("x_from_h_s()", "ref.x(0)", 1, "{'h', 's'}")),
    _task("qiskit", "rzz_from_cx", "rzz_from_cx(theta: float)", "return a 2-qubit circuit equal to RZZ(theta) using only cx and rz.",
          "qc = QuantumCircuit(2)\nqc.cx(0, 1)\nqc.rz(theta, 1)\nqc.cx(0, 1)\nreturn qc",
          "qc = QuantumCircuit(2)\nqc.cx(0, 1)\nqc.rz(2 * theta, 1)\nqc.cx(0, 1)\nreturn qc",
          "for t in (0.37, 2.1):\n" + "".join(f"    {ln}\n" for ln in _unitary("rzz_from_cx(t)", "ref.rzz(t, 0, 1)", 2, "{'cx', 'rz'}").split("\n") if ln)),
    _task("qiskit", "crz_from_cx", "crz_from_cx(theta: float)", "return a 2-qubit circuit equal to CRZ(theta) with control 0 and target 1 using only cx and rz.",
          "qc = QuantumCircuit(2)\nqc.rz(theta / 2, 1)\nqc.cx(0, 1)\nqc.rz(-theta / 2, 1)\nqc.cx(0, 1)\nreturn qc",
          "qc = QuantumCircuit(2)\nqc.rz(theta / 2, 1)\nqc.cx(0, 1)\nqc.rz(theta / 2, 1)\nqc.cx(0, 1)\nreturn qc",
          "for t in (0.81, -1.4):\n" + "".join(f"    {ln}\n" for ln in _unitary("crz_from_cx(t)", "ref.crz(t, 0, 1)", 2, "{'cx', 'rz'}").split("\n") if ln)),
    _task("qiskit", "qft3", "qft3()", "return a 3-qubit circuit implementing the QFT (same unitary as QFTGate(3)) using only h, cp and swap.",
          "qc = QuantumCircuit(3)\nqc.h(2)\nqc.cp(np.pi / 2, 1, 2)\nqc.cp(np.pi / 4, 0, 2)\nqc.h(1)\nqc.cp(np.pi / 2, 0, 1)\nqc.h(0)\nqc.swap(0, 2)\nreturn qc",
          "qc = QuantumCircuit(3)\nqc.h(2)\nqc.cp(np.pi / 2, 1, 2)\nqc.cp(np.pi / 4, 0, 2)\nqc.h(1)\nqc.cp(np.pi / 2, 0, 1)\nqc.h(0)\nreturn qc",
          "qc = qft3()\nassert set(qc.count_ops()) <= {'h', 'cp', 'swap'}\n"
          "w = np.exp(2j * np.pi / 8)\nm = np.array([[w ** (j * k) for k in range(8)] for j in range(8)]) / np.sqrt(8)\n"
          "assert Operator(qc).equiv(Operator(m), atol=1e-6)\n"),
    _task("qiskit", "xx_expectation", "xx_expectation(theta: float)", "prepare cos(theta/2)|00> + sin(theta/2)|11> and return the float expectation value of X tensor X.",
          "from qiskit.quantum_info import Statevector, SparsePauliOp\nqc = QuantumCircuit(2)\nqc.ry(theta, 0)\nqc.cx(0, 1)\nreturn float(Statevector(qc).expectation_value(SparsePauliOp('XX')).real)",
          "return float(np.cos(theta))",
          "for t in (0.0, 0.4, 1.3, 2.9):\n    assert abs(xx_expectation(t) - np.sin(t)) < 1e-6\n"),
    _task("qiskit", "reduced_purity", "reduced_purity(theta: float)", "prepare cos(theta/2)|00> + sin(theta/2)|11> and return the purity Tr(rho^2) of qubit 0 alone.",
          "from qiskit.quantum_info import Statevector, partial_trace\nqc = QuantumCircuit(2)\nqc.ry(theta, 0)\nqc.cx(0, 1)\nreturn float(partial_trace(Statevector(qc), [1]).purity().real)",
          "return 1.0",
          "for t in (0.0, 0.7, np.pi / 2, 2.2):\n    assert abs(reduced_purity(t) - (np.cos(t / 2) ** 4 + np.sin(t / 2) ** 4)) < 1e-6\n"),
    _task("qiskit", "phase_oracle_101", "phase_oracle_101()", "return a 3-qubit circuit flipping the sign of basis state |101> only (qubit 0 rightmost), up to global phase.",
          "qc = QuantumCircuit(3)\nqc.x(1)\nqc.ccz(0, 1, 2)\nqc.x(1)\nreturn qc",
          "qc = QuantumCircuit(3)\nqc.x(0)\nqc.ccz(0, 1, 2)\nqc.x(0)\nreturn qc",
          "d = np.ones(8)\nd[5] = -1\nassert Operator(phase_oracle_101()).equiv(Operator(np.diag(d)), atol=1e-6)\n"),
    _task("qiskit", "increment_2q", "increment_2q()", "return a 2-qubit circuit mapping |x> to |x+1 mod 4> (qubit 0 is the low bit).",
          "qc = QuantumCircuit(2)\nqc.cx(0, 1)\nqc.x(0)\nreturn qc",
          "qc = QuantumCircuit(2)\nqc.x(0)\nqc.cx(0, 1)\nreturn qc",
          "m = np.zeros((4, 4))\nfor x in range(4):\n    m[(x + 1) % 4, x] = 1\nassert Operator(increment_2q()).equiv(Operator(m), atol=1e-6)\n"),
)


def _peek(sim_fn: str, body: str) -> str:
    """Harness: run the returned stim.Circuit (measurement-free) on a tableau simulator and assert on it."""
    return f"c = {sim_fn}()\nassert c.num_measurements == 0\ns = stim.TableauSimulator()\ns.do(c)\n{body}"


def _stabs(*pauli: str) -> str:
    return "".join(f"assert s.peek_observable_expectation(stim.PauliString('{p.lstrip('-')}')) == {-1 if p.startswith('-') else 1}\n" for p in pauli)


_STIM = (
    _task("stim", "ghz4", "ghz4()", "return a stim.Circuit (no measurements) preparing the 4-qubit GHZ state.",
          "return stim.Circuit('H 0\\nCX 0 1 1 2 2 3')", "return stim.Circuit('H 0\\nCX 0 1 1 2')",
          _peek("ghz4", _stabs("XXXX", "ZZ__", "_ZZ_", "__ZZ"))),
    _task("stim", "singlet", "singlet()", "return a stim.Circuit (no measurements) preparing (|01> - |10>)/sqrt(2).",
          "return stim.Circuit('X 0 1\\nH 0\\nCX 0 1')", "return stim.Circuit('X 1\\nH 0\\nCX 0 1')",
          _peek("singlet", _stabs("-XX", "-ZZ"))),
    _task("stim", "cluster3", "cluster3()", "return a stim.Circuit (no measurements) preparing the 3-qubit linear cluster state.",
          "return stim.Circuit('H 0 1 2\\nCZ 0 1 1 2')", "return stim.Circuit('H 0 1 2\\nCZ 0 1 0 2')",
          _peek("cluster3", _stabs("XZ_", "ZXZ", "_ZX"))),
    _task("stim", "minus_one", "minus_one()", "return a stim.Circuit (no measurements) preparing qubit 0 in |-> and qubit 1 in |1>.",
          "return stim.Circuit('X 0 1\\nH 0')", "return stim.Circuit('H 0\\nX 1')",
          _peek("minus_one", _stabs("-X_", "-_Z"))),
    _task("stim", "y_eigenstate", "y_eigenstate()", "return a stim.Circuit (no measurements) preparing the -1 eigenstate of Y on qubit 0.",
          "return stim.Circuit('H 0\\nS_DAG 0')", "return stim.Circuit('H 0\\nS 0')",
          _peek("y_eigenstate", _stabs("-Y"))),
    _task("stim", "minus_logical_rep3", "minus_logical_rep3()", "return a stim.Circuit (no measurements) preparing (|000> - |111>)/sqrt(2) on qubits 0,1,2.",
          "return stim.Circuit('H 0\\nCX 0 1 0 2\\nZ 0')", "return stim.Circuit('H 0\\nCX 0 1 0 2')",
          _peek("minus_logical_rep3", _stabs("-XXX", "ZZ_", "_ZZ"))),
    _task("stim", "swap_cnots", "swap_cnots()", "return a stim.Circuit using only CX gates that is equivalent to SWAP 0 1.",
          "return stim.Circuit('CX 0 1\\nCX 1 0\\nCX 0 1')", "return stim.Circuit('CX 0 1\\nCX 1 0')",
          "c = swap_cnots()\nassert {i.name for i in c} == {'CX'}\nassert c.to_tableau() == stim.Circuit('SWAP 0 1').to_tableau()\n"),
    _task("stim", "cz_from_cx", "cz_from_cx()", "return a stim.Circuit using only H and CX equivalent to CZ 0 1.",
          "return stim.Circuit('H 1\\nCX 0 1\\nH 1')", "return stim.Circuit('H 0\\nCX 0 1\\nH 1')",
          "c = cz_from_cx()\nassert {i.name for i in c} <= {'H', 'CX'}\nassert c.to_tableau() == stim.Circuit('CZ 0 1').to_tableau()\n"),
    _task("stim", "s_dag_from_s", "s_dag_from_s()", "return a stim.Circuit using only the S gate on qubit 0 equivalent to S_DAG 0.",
          "return stim.Circuit('S 0\\nS 0\\nS 0')", "return stim.Circuit('S 0\\nS 0')",
          "c = s_dag_from_s()\nassert {i.name for i in c} == {'S'}\nassert c.to_tableau() == stim.Circuit('S_DAG 0').to_tableau()\n"),
    _task("stim", "phase_flip_detectors", "phase_flip_detectors(q: int)", "3 data qubits in |+++> (RX 0 1 2); apply Z_ERROR(1) on qubit q; measure MPP X0*X1 and X1*X2 and declare one DETECTOR on each, in that order; return the stim.Circuit.",
          "return stim.Circuit(f'RX 0 1 2\\nZ_ERROR(1) {q}\\nMPP X0*X1 X1*X2\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]')",
          "return stim.Circuit(f'RX 0 1 2\\nZ_ERROR(1) {q}\\nMPP X0*X1 X1*X2\\nDETECTOR rec[-1]\\nDETECTOR rec[-2]')",
          "for q, e in ((0, [1, 0]), (1, [1, 1]), (2, [0, 1])):\n    c = phase_flip_detectors(q)\n    assert 'Z_ERROR' in str(c)\n    assert c.compile_detector_sampler(seed=1).sample(4).astype(int).tolist() == [e] * 4\n"),
    _task("stim", "rep5_syndrome", "rep5_syndrome(q: int)", "5 data qubits 0..4 in |0>, X_ERROR(1) on qubit q, ancillas 5..8 measuring Z_i Z_{i+1} with CX then M; declare DETECTOR for each ancilla in order i=0..3; return the stim.Circuit.",
          "c = stim.Circuit()\nc.append('X_ERROR', [q], 1)\nfor i in range(4):\n    c.append('CX', [i, 5 + i, i + 1, 5 + i])\nc.append('M', [5, 6, 7, 8])\nfor k in range(4, 0, -1):\n    c.append('DETECTOR', [stim.target_rec(-k)])\nreturn c",
          "c = stim.Circuit()\nc.append('X_ERROR', [q], 1)\nfor i in range(4):\n    c.append('CX', [i, 5 + i])\nc.append('M', [5, 6, 7, 8])\nfor k in range(4, 0, -1):\n    c.append('DETECTOR', [stim.target_rec(-k)])\nreturn c",
          "for q in range(5):\n    e = [int(q in (i, i + 1)) for i in range(4)]\n    assert 'X_ERROR' in str(rep5_syndrome(q))\n    assert rep5_syndrome(q).compile_detector_sampler(seed=1).sample(1).astype(int).tolist() == [e]\n"),
    _task("stim", "teleport", "teleport(prep: str)", "return a stim.Circuit that applies the gate named `prep` (e.g. 'X' or 'H') to qubit 0, teleports qubit 0 to qubit 2 with a Bell pair on 1,2, using measurement-controlled CX rec and CZ rec corrections.",
          "return stim.Circuit(f'{prep} 0\\nH 1\\nCX 1 2\\nCX 0 1\\nH 0\\nM 0 1\\nCX rec[-1] 2\\nCZ rec[-2] 2')",
          "return stim.Circuit(f'{prep} 0\\nH 1\\nCX 1 2\\nCX 0 1\\nH 0\\nM 0 1\\nCX rec[-2] 2\\nCZ rec[-1] 2')",
          "for prep, obs in (('I', 'Z'), ('X', '-Z'), ('H', 'X'), ('H_YZ', 'Y')):\n    for seed in range(12):\n        s = stim.TableauSimulator(seed=seed)\n        s.do(teleport(prep))\n        assert s.peek_observable_expectation(stim.PauliString('__' + obs[-1])) == (-1 if obs.startswith('-') else 1)\n"),
    _task("stim", "bell_measurement", "bell_measurement(prep: str)", "return a stim.Circuit that starts with the text `prep`, then performs a Bell-basis measurement of qubits 0,1 with CX 0 1, H 0, M 0 1.",
          "return stim.Circuit(prep + '\\nCX 0 1\\nH 0\\nM 0 1')", "return stim.Circuit(prep + '\\nH 0\\nCX 0 1\\nM 0 1')",
          "for extra, e in (('', [0, 0]), ('Z 0', [1, 0]), ('X 1', [0, 1]), ('X 1\\nZ 0', [1, 1])):\n    c = bell_measurement('H 0\\nCX 0 1\\n' + extra)\n    assert c.compile_sampler(seed=3).sample(8).astype(int).tolist() == [e] * 8\n"),
    _task("stim", "noisy_memory", "noisy_memory(p: float)", "one qubit: R 0, X_ERROR(p) 0, M 0, DETECTOR rec[-1] and OBSERVABLE_INCLUDE(0) rec[-1]; return the stim.Circuit.",
          "return stim.Circuit(f'R 0\\nX_ERROR({p}) 0\\nM 0\\nDETECTOR rec[-1]\\nOBSERVABLE_INCLUDE(0) rec[-1]')",
          "return stim.Circuit(f'R 0\\nDEPOLARIZE1({p}) 0\\nM 0\\nDETECTOR rec[-1]\\nOBSERVABLE_INCLUDE(0) rec[-1]')",
          "for p in (0.125, 0.25):\n    d = noisy_memory(p).detector_error_model()\n    errs = [i for i in d.flattened() if i.type == 'error']\n    assert len(errs) == 1 and abs(errs[0].args_copy()[0] - p) < 1e-9\n    assert str(errs[0].targets_copy()) == str([stim.target_relative_detector_id(0), stim.target_logical_observable_id(0)])\n"),
    _task("stim", "graph_star4", "graph_star4()", "return a stim.Circuit (no measurements) preparing the 4-qubit star graph state with centre qubit 0.",
          "return stim.Circuit('H 0 1 2 3\\nCZ 0 1 0 2 0 3')", "return stim.Circuit('H 0 1 2 3\\nCZ 0 1 1 2 2 3')",
          _peek("graph_star4", _stabs("XZZZ", "ZX__", "Z_X_", "Z__X"))),
    _task("stim", "pauli_product", "pauli_product(a: str, b: str)", "return the stim.PauliString equal to the product PauliString(a) * PauliString(b).",
          "return stim.PauliString(a) * stim.PauliString(b)", "return stim.PauliString(b) * stim.PauliString(a)",
          "assert pauli_product('X', 'Z') == stim.PauliString('-iY')\nassert pauli_product('XY', 'YX') == stim.PauliString('ZZ')\nassert pauli_product('Z_', 'X_') == stim.PauliString('iY_')\n"),
)


def _close(expr: str, expected: str) -> str:
    return f"assert np.allclose({expr}, {expected}, atol=1e-6)\n"


def _kraus(call: str, n_dim: int, channel: str) -> str:
    """Harness: trace preservation plus equality with the textbook channel on a generic mixed state."""
    return (
        f"ks = {call}\nassert all(isinstance(k, qt.Qobj) for k in ks)\nm = [k.full() for k in ks]\n"
        f"assert np.allclose(sum(k.conj().T @ k for k in m), np.eye({n_dim}), atol=1e-9)\n"
        "r = np.array([[0.7, 0.2 - 0.15j], [0.2 + 0.15j, 0.3]])\n"
        "out = sum(k @ r @ k.conj().T for k in m)\n"
        f"X = np.array([[0, 1], [1, 0]])\nY = np.array([[0, -1j], [1j, 0]])\nZ = np.diag([1, -1])\nassert np.allclose(out, {channel}, atol=1e-9)\n"
    )


_QUTIP = (
    _task("qutip", "bit_flip_kraus", "bit_flip_kraus(p: float)", "return the list of Kraus Qobj of the bit-flip channel rho -> (1-p) rho + p X rho X.",
          "return [np.sqrt(1 - p) * qt.qeye(2), np.sqrt(p) * qt.sigmax()]", "return [(1 - p) * qt.qeye(2), p * qt.sigmax()]",
          "p = 0.3\n" + _kraus("bit_flip_kraus(p)", 2, "(1 - p) * r + p * X @ r @ X")),
    _task("qutip", "phase_damping_kraus", "phase_damping_kraus(lam: float)", "return the Kraus Qobj list that keeps the populations and multiplies the coherences by sqrt(1-lam).",
          "return [qt.Qobj([[1, 0], [0, np.sqrt(1 - lam)]]), qt.Qobj([[0, 0], [0, np.sqrt(lam)]])]",
          "return [qt.Qobj([[1, 0], [0, np.sqrt(1 - lam)]]), qt.Qobj([[0, np.sqrt(lam)], [0, 0]])]",
          "lam = 0.36\n" + _kraus("phase_damping_kraus(lam)", 2, "r * np.array([[1, np.sqrt(1 - lam)], [np.sqrt(1 - lam), 1]])")),
    _task("qutip", "y_flip_kraus", "y_flip_kraus(p: float)", "return the Kraus Qobj list of rho -> (1-p) rho + p Y rho Y.",
          "return [np.sqrt(1 - p) * qt.qeye(2), np.sqrt(p) * qt.sigmay()]", "return [np.sqrt(1 - p) * qt.qeye(2), np.sqrt(p) * qt.sigmaz()]",
          "p = 0.2\n" + _kraus("y_flip_kraus(p)", 2, "(1 - p) * r + p * Y @ r @ Y")),
    _task("qutip", "reset_kraus", "reset_kraus()", "return the Kraus Qobj list of the reset channel mapping every 1-qubit state to |0><0|.",
          "return [qt.Qobj([[1, 0], [0, 0]]), qt.Qobj([[0, 1], [0, 0]])]", "return [qt.Qobj([[1, 0], [0, 0]])]",
          _kraus("reset_kraus()", 2, "np.diag([1, 0])")),
    _task("qutip", "negativity", "negativity(rho)", "return the entanglement negativity (sum of |negative eigenvalues| of the partial transpose) of a two-qubit Qobj density matrix.",
          "e = qt.partial_transpose(rho, [0, 1]).eigenenergies()\nreturn float(-sum(x for x in e if x < 0))",
          "e = rho.eigenenergies()\nreturn float(-sum(x for x in e if x < 0))",
          "b = (qt.tensor(qt.basis(2, 0), qt.basis(2, 0)) + qt.tensor(qt.basis(2, 1), qt.basis(2, 1))).unit()\n"
          "bell = qt.ket2dm(b)\nmix = qt.tensor(qt.qeye(2), qt.qeye(2)) / 4\n"
          "assert abs(negativity(bell) - 0.5) < 1e-6\nassert abs(negativity(mix)) < 1e-9\nassert abs(negativity(0.8 * bell + 0.2 * mix) - 0.35) < 1e-6\n"),
    _task("qutip", "bloch_vector", "bloch_vector(rho)", "return the list [x, y, z] of Pauli expectation values of a 1-qubit Qobj density matrix.",
          "return [float(qt.expect(s, rho)) for s in (qt.sigmax(), qt.sigmay(), qt.sigmaz())]",
          "m = rho.full()\nreturn [float(2 * m[0, 1].real), float(2 * m[0, 1].imag), float((m[0, 0] - m[1, 1]).real)]",
          "r = qt.Qobj([[0.7, 0.2 - 0.15j], [0.2 + 0.15j, 0.3]])\n" + _close("bloch_vector(r)", "[0.4, 0.3, 0.4]")),
    _task("qutip", "gibbs_state", "gibbs_state(H, beta: float)", "return the thermal Qobj exp(-beta H) / Tr(exp(-beta H)).",
          "r = (-beta * H).expm()\nreturn r / r.tr()", "r = (beta * H).expm()\nreturn r / r.tr()",
          "out = gibbs_state(qt.sigmaz(), 0.7)\nz = np.exp(-0.7) + np.exp(0.7)\n" + _close("out.full()", "np.diag([np.exp(-0.7) / z, np.exp(0.7) / z])")
          + "out = gibbs_state(qt.sigmax(), 1.1)\n" + _close("qt.expect(qt.sigmax(), out)", "-np.tanh(1.1)")),
    _task("qutip", "rabi_population", "rabi_population(omega: float, t: float)", "start in |0>, evolve under H = omega/2 * sigmax, return the population of |1> at time t.",
          "u = (-1j * (omega / 2) * qt.sigmax() * t).expm()\nreturn float(abs((u * qt.basis(2, 0)).full()[1, 0]) ** 2)",
          "u = (-1j * omega * qt.sigmax() * t).expm()\nreturn float(abs((u * qt.basis(2, 0)).full()[1, 0]) ** 2)",
          "for w, t in ((1.0, 0.5), (2.3, 1.7), (0.4, 3.0)):\n    assert abs(rabi_population(w, t) - np.sin(w * t / 2) ** 2) < 1e-6\n"),
    _task("qutip", "decay_population", "decay_population(gamma: float, t: float)", "start in the excited state basis(2,0) with sigmaz energy, evolve with qt.mesolve, H = 0 and collapse operator sqrt(gamma)*sigmam, return the excited population at time t.",
          "r = qt.mesolve(0 * qt.sigmaz(), qt.basis(2, 0), np.linspace(0, t, 50), [np.sqrt(gamma) * qt.sigmam()], e_ops=[qt.basis(2, 0).proj()])\nreturn float(r.expect[0][-1])",
          "r = qt.mesolve(0 * qt.sigmaz(), qt.basis(2, 0), np.linspace(0, t, 50), [gamma * qt.sigmam()], e_ops=[qt.basis(2, 0).proj()])\nreturn float(r.expect[0][-1])",
          "for g, t in ((0.5, 1.0), (1.8, 0.9)):\n    assert abs(decay_population(g, t) - np.exp(-g * t)) < 1e-4\n"),
    _task("qutip", "coherent_mean_n", "coherent_mean_n(alpha: float)", "return <n> of the coherent state |alpha> in a 30-level Fock space.",
          "psi = qt.coherent(30, alpha)\nreturn float(qt.expect(qt.num(30), psi))", "return float(abs(alpha))",
          "for a in (0.5, 1.5, 2.0):\n    assert abs(coherent_mean_n(a) - a * a) < 1e-5\n"),
    _task("qutip", "pauli_commutator", "pauli_commutator()", "return the Qobj commutator [sigmax, sigmay].",
          "return qt.commutator(qt.sigmax(), qt.sigmay())", "return qt.commutator(qt.sigmay(), qt.sigmax())",
          _close("pauli_commutator().full()", "np.diag([2j, -2j])")),
    _task("qutip", "trace_distance_states", "state_trace_distance(theta: float)", "return the trace distance between |0><0| and the pure state cos(theta/2)|0> + sin(theta/2)|1>.",
          "a = qt.basis(2, 0)\nb = np.cos(theta / 2) * qt.basis(2, 0) + np.sin(theta / 2) * qt.basis(2, 1)\nreturn float(qt.tracedist(a.proj(), b.proj()))",
          "return float(1 - np.cos(theta / 2) ** 2)",
          "for t in (0.3, 1.2, 2.5):\n    assert abs(state_trace_distance(t) - abs(np.sin(t / 2))) < 1e-6\n"),
    _task("qutip", "fidelity_depolarized", "noisy_fidelity(p: float)", "return the squared Uhlmann fidelity F = <psi|rho|psi> between |0> and rho = (1-p)|0><0| + p I/2.",
          "psi = qt.basis(2, 0)\nrho = (1 - p) * psi.proj() + p * qt.qeye(2) / 2\nreturn float(qt.expect(rho, psi))",
          "psi = qt.basis(2, 0)\nrho = (1 - p) * psi.proj() + p * qt.qeye(2) / 2\nreturn float(qt.fidelity(rho, psi))",
          "for p in (0.1, 0.5, 0.9):\n    assert abs(noisy_fidelity(p) - (1 - p / 2)) < 1e-6\n"),
    _task("qutip", "partial_trace_w", "w_reduced()", "return the reduced Qobj density matrix of qubit 0 of the 3-qubit W state.",
          "k = lambda a, b, c: qt.tensor(qt.basis(2, a), qt.basis(2, b), qt.basis(2, c))\nw = (k(1, 0, 0) + k(0, 1, 0) + k(0, 0, 1)).unit()\nreturn w.proj().ptrace(0)",
          "return qt.qeye(2) / 2", _close("w_reduced().full()", "np.diag([2 / 3, 1 / 3])")),
    _task("qutip", "xx_chain_ground", "xx_chain_ground(j: float)", "return the ground-state energy of H = j (XXI + IXX + YYI + IYY) on 3 qubits, j > 0.",
          "x, y, i = qt.sigmax(), qt.sigmay(), qt.qeye(2)\nH = sum(qt.tensor(s, s, i) + qt.tensor(i, s, s) for s in (x, y))\nreturn float((j * H).eigenenergies()[0])",
          "x, y, i = qt.sigmax(), qt.sigmay(), qt.qeye(2)\nH = sum(qt.tensor(s, s, i) + qt.tensor(s, i, s) + qt.tensor(i, s, s) for s in (x, y))\nreturn float((j * H).eigenenergies()[0])",
          "for j in (0.5, 1.3):\n    assert abs(xx_chain_ground(j) + 2 * np.sqrt(2) * j) < 1e-6\n"),
    _task("qutip", "concurrence_werner", "werner_concurrence(p: float)", "return the concurrence of p|Psi-><Psi-| + (1-p) I/4.",
          "a, b = qt.basis(2, 0), qt.basis(2, 1)\ns = (qt.tensor(a, b) - qt.tensor(b, a)).unit()\nrho = p * s.proj() + (1 - p) * qt.tensor(qt.qeye(2), qt.qeye(2)) / 4\nreturn float(qt.concurrence(rho))",
          "return float(p)",
          "for p in (0.2, 0.5, 0.9):\n    assert abs(werner_concurrence(p) - max(0.0, (3 * p - 1) / 2)) < 1e-6\n"),
)

QUANTUM_X3_TASKS: tuple[QuantumBenchmarkTask, ...] = _QISKIT + _STIM + _QUTIP
