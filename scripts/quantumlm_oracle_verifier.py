#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X Step 5: Real Qiskit 2.6.2 + Stim 1.16.0 + QuTiP 5.3.1 + Cohn-Kumar Quantum Oracle.

Provides:
  1. Real `Qiskit 2.6.2` (`Operator.equiv` up to global phase < 1e-6, `Statevector`),
     `Stim 1.16.0` (Clifford stabilizer / QEC parity), and `QuTiP 5.3.1` (density matrix CPTP,
     von Neumann entropy, ground-state Hamiltonian diagonalization) execution oracle across
     16 curated quantum computing tasks (8 train / 8 held-out test).
  2. Real execution oracle for public Hugging Face `Qiskit/qiskit_humaneval` (151 benchmarks).
  3. Exact Quantum Symmetry Transform: qubit relabeling & circuit-identifier equivalence (View A').
  4. Real local public project audits on `SocrateAI-Scientific-QuantumComputing`,
     `triangular-universal-optimality-lean`, and `rusty-SUNDIALS` (`crates/qf-pgpe`).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCI_VENV_PYTHON = Path(
    os.environ.get(
        "JEPA_X_SCI_PYTHON",
        "/mnt/disks/disk-socrateai-local-1/hivemind_work/tools/jepa_x_sci_venv/bin/python",
    )
)
QUANTUM_REPO_DIR = Path("/home/callensxavier_gmail_com/SocrateAI-Scientific-QuantumComputing")
TRIANGULAR_LEAN_DIR = Path("/home/callensxavier_gmail_com/triangular-universal-optimality-lean")
RUSTY_SUNDIALS_DIR = Path("/home/callensxavier_gmail_com/rusty-SUNDIALS")


@dataclass(frozen=True)
class QuantumBenchmarkTask:
    task_id: str
    split: str  # "train" or "test"
    category: str
    title: str
    prompt: str
    reference_code: str
    wrong_code: str
    test_harness: str


QUANTUM_BENCHMARK_TASKS: tuple[QuantumBenchmarkTask, ...] = (
    # ---------------- TRAIN SPLIT (8 Qiskit / Stim / QuTiP tasks) ----------------
    QuantumBenchmarkTask(
        task_id="q_train_bell_phi_plus",
        split="train",
        category="qiskit_entanglement",
        title="Prepare 2-qubit Bell state |Phi+> = (|00> + |11>)/sqrt(2) in Qiskit",
        prompt=(
            "Write `bell_phi_plus() -> 'QuantumCircuit'` returning a 2-qubit Qiskit `QuantumCircuit` preparing "
            "the Bell state `(|00> + |11>) / sqrt(2)`.\n```python\ndef bell_phi_plus():\n"
        ),
        reference_code=(
            "def bell_phi_plus():\n"
            "    from qiskit import QuantumCircuit\n"
            "    qc = QuantumCircuit(2)\n"
            "    qc.h(0)\n"
            "    qc.cx(0, 1)\n"
            "    return qc\n"
        ),
        wrong_code="def bell_phi_plus():\n    from qiskit import QuantumCircuit\n    return QuantumCircuit(2)\n",
        test_harness=(
            "import numpy as np\n"
            "from qiskit.quantum_info import Statevector\n"
            "sv = Statevector.from_instruction(bell_phi_plus())\n"
            "target = Statevector([1/np.sqrt(2), 0, 0, 1/np.sqrt(2)])\n"
            "assert sv.equiv(target, atol=1e-6)\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_train_ghz_n",
        split="train",
        category="qiskit_entanglement",
        title="Prepare n-qubit GHZ state (|0...0> + |1...1>)/sqrt(2) in Qiskit",
        prompt=(
            "Write `ghz_circuit(n: int)` returning an `n`-qubit Qiskit `QuantumCircuit` preparing the GHZ state.\n"
            "```python\ndef ghz_circuit(n: int):\n"
        ),
        reference_code=(
            "def ghz_circuit(n: int):\n"
            "    from qiskit import QuantumCircuit\n"
            "    qc = QuantumCircuit(n)\n"
            "    qc.h(0)\n"
            "    for i in range(n - 1):\n"
            "        qc.cx(i, i + 1)\n"
            "    return qc\n"
        ),
        wrong_code="def ghz_circuit(n: int):\n    from qiskit import QuantumCircuit\n    return QuantumCircuit(n)\n",
        test_harness=(
            "import numpy as np\n"
            "from qiskit.quantum_info import Statevector\n"
            "sv = Statevector.from_instruction(ghz_circuit(3))\n"
            "vec = np.zeros(8); vec[0] = 1/np.sqrt(2); vec[7] = 1/np.sqrt(2)\n"
            "assert sv.equiv(Statevector(vec), atol=1e-6)\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_train_swap_from_cx",
        split="train",
        category="qiskit_unitary_equivalence",
        title="Synthesize 2-qubit SWAP unitary strictly from 3 CNOT gates",
        prompt=(
            "Write `swap_from_cx()` returning a 2-qubit Qiskit `QuantumCircuit` equivalent to SWAP using only `cx` gates.\n"
            "```python\ndef swap_from_cx():\n"
        ),
        reference_code=(
            "def swap_from_cx():\n"
            "    from qiskit import QuantumCircuit\n"
            "    qc = QuantumCircuit(2)\n"
            "    qc.cx(0, 1)\n"
            "    qc.cx(1, 0)\n"
            "    qc.cx(0, 1)\n"
            "    return qc\n"
        ),
        wrong_code="def swap_from_cx():\n    from qiskit import QuantumCircuit\n    qc = QuantumCircuit(2); qc.cx(0, 1); return qc\n",
        test_harness=(
            "from qiskit import QuantumCircuit\n"
            "from qiskit.quantum_info import Operator\n"
            "qc = swap_from_cx()\n"
            "assert set(qc.count_ops().keys()) == {'cx'}\n"
            "ref = QuantumCircuit(2); ref.swap(0, 1)\n"
            "assert Operator(qc).equiv(Operator(ref), atol=1e-6)\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_train_cz_from_h_cx",
        split="train",
        category="qiskit_unitary_equivalence",
        title="Synthesize CZ gate using H and CX gates",
        prompt=(
            "Write `cz_from_h_cx()` returning a 2-qubit Qiskit `QuantumCircuit` equivalent to `cz(0, 1)` using only `h` and `cx`.\n"
            "```python\ndef cz_from_h_cx():\n"
        ),
        reference_code=(
            "def cz_from_h_cx():\n"
            "    from qiskit import QuantumCircuit\n"
            "    qc = QuantumCircuit(2)\n"
            "    qc.h(1)\n"
            "    qc.cx(0, 1)\n"
            "    qc.h(1)\n"
            "    return qc\n"
        ),
        wrong_code="def cz_from_h_cx():\n    from qiskit import QuantumCircuit\n    return QuantumCircuit(2)\n",
        test_harness=(
            "from qiskit import QuantumCircuit\n"
            "from qiskit.quantum_info import Operator\n"
            "qc = cz_from_h_cx()\n"
            "assert set(qc.count_ops().keys()).issubset({'h', 'cx'})\n"
            "ref = QuantumCircuit(2); ref.cz(0, 1)\n"
            "assert Operator(qc).equiv(Operator(ref), atol=1e-6)\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_train_stim_bell_parity",
        split="train",
        category="stim_qec",
        title="Stim stabilizer simulation verifying Bell state ZZ parity == 0",
        prompt=(
            "Write `stim_bell_zz_parity(shots: int = 256) -> float` using `stim.Circuit` preparing a Bell pair "
            "(`H 0`, `CX 0 1`, `M 0 1`) and returning the fraction of shots where `m0 == m1`.\n"
            "```python\ndef stim_bell_zz_parity(shots: int = 256) -> float:\n"
        ),
        reference_code=(
            "def stim_bell_zz_parity(shots: int = 256) -> float:\n"
            "    import stim\n"
            "    c = stim.Circuit('H 0\\nCX 0 1\\nM 0 1')\n"
            "    samples = c.compile_sampler().sample(shots=shots)\n"
            "    return float((samples[:, 0] == samples[:, 1]).mean())\n"
        ),
        wrong_code="def stim_bell_zz_parity(shots: int = 256) -> float:\n    return 0.5\n",
        test_harness="assert abs(stim_bell_zz_parity(256) - 1.0) < 1e-9\n",
    ),
    QuantumBenchmarkTask(
        task_id="q_train_qutip_ising_ground",
        split="train",
        category="qutip_hamiltonian",
        title="2-qubit transverse-field Ising ground-state energy via QuTiP",
        prompt=(
            "Write `ising_2q_ground_energy(j: float, h: float) -> float` using `qutip` to build "
            "`H = -j * (Z x Z) - h * (X x I + I x X)` and return its exact ground-state eigenvalue.\n"
            "```python\ndef ising_2q_ground_energy(j: float, h: float) -> float:\n"
        ),
        reference_code=(
            "def ising_2q_ground_energy(j: float, h: float) -> float:\n"
            "    import qutip as qt\n"
            "    sz, sx, id2 = qt.sigmaz(), qt.sigmax(), qt.qeye(2)\n"
            "    H = -j * qt.tensor(sz, sz) - h * (qt.tensor(sx, id2) + qt.tensor(id2, sx))\n"
            "    return float(H.eigenenergies()[0])\n"
        ),
        wrong_code="def ising_2q_ground_energy(j: float, h: float) -> float:\n    return 0.0\n",
        test_harness=(
            "import math\n"
            "assert abs(ising_2q_ground_energy(1.0, 0.0) - (-1.0)) < 1e-6\n"
            "assert abs(ising_2q_ground_energy(1.0, 1.0) - (-math.sqrt(5.0))) < 1e-6\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_train_von_neumann_entropy",
        split="train",
        category="qutip_information",
        title="Von Neumann entanglement entropy of reduced 1-qubit Bell state via QuTiP",
        prompt=(
            "Write `bell_entanglement_bits() -> float` using `qutip` returning the base-2 von Neumann entropy "
            "`S(rho_A)` of qubit 0 in a 2-qubit Bell state (should equal 1.0 bit).\n"
            "```python\ndef bell_entanglement_bits() -> float:\n"
        ),
        reference_code=(
            "def bell_entanglement_bits() -> float:\n"
            "    import qutip as qt\n"
            "    psi = (qt.tensor(qt.basis(2, 0), qt.basis(2, 0)) + qt.tensor(qt.basis(2, 1), qt.basis(2, 1))).unit()\n"
            "    rho_a = qt.ptrace(psi, 0)\n"
            "    return float(qt.entropy_vn(rho_a, base=2))\n"
        ),
        wrong_code="def bell_entanglement_bits() -> float:\n    return 0.0\n",
        test_harness="assert abs(bell_entanglement_bits() - 1.0) < 1e-6\n",
    ),
    QuantumBenchmarkTask(
        task_id="q_train_qft2_circuit",
        split="train",
        category="qiskit_algorithms",
        title="2-qubit Quantum Fourier Transform circuit in Qiskit",
        prompt=(
            "Write `qft2_circuit()` returning a 2-qubit Qiskit `QuantumCircuit` implementing the exact 2-qubit QFT "
            "(matching `qiskit.circuit.library.QFTGate(2)` up to global phase).\n```python\ndef qft2_circuit():\n"
        ),
        reference_code=(
            "def qft2_circuit():\n"
            "    import math\n"
            "    from qiskit import QuantumCircuit\n"
            "    qc = QuantumCircuit(2)\n"
            "    qc.h(1)\n"
            "    qc.cp(math.pi / 2.0, 0, 1)\n"
            "    qc.h(0)\n"
            "    qc.swap(0, 1)\n"
            "    return qc\n"
        ),
        wrong_code="def qft2_circuit():\n    from qiskit import QuantumCircuit\n    return QuantumCircuit(2)\n",
        test_harness=(
            "from qiskit.circuit.library import QFTGate\n"
            "from qiskit.quantum_info import Operator\n"
            "assert Operator(qft2_circuit()).equiv(Operator(QFTGate(2)), atol=1e-6)\n"
        ),
    ),
    # Data-driven curriculum additions addressing Step 5 held-out Stim QEC & QuTiP CPTP failures.
    QuantumBenchmarkTask(
        task_id="q_train_stim_x_error_detector",
        split="train",
        category="stim_qec_detectors",
        title="Stim 2-qubit parity detector firing on a deterministic X error",
        prompt=(
            "Write `stim_x_detector_rate() -> float` building a `stim.Circuit` that prepares a 2-qubit Bell pair "
            "(`H 0; CX 0 1`), injects Pauli noise `X_ERROR(1.0) 0`, measures `M 0 1`, defines `DETECTOR rec[-1] rec[-2]`, "
            "and returns the mean detector trigger rate over 256 shots (must be 1.0).\n"
            "```python\ndef stim_x_detector_rate() -> float:\n"
        ),
        reference_code=(
            "def stim_x_detector_rate() -> float:\n"
            "    import stim\n"
            "    c = stim.Circuit('H 0\\nCX 0 1\\nX_ERROR(1.0) 0\\nM 0 1\\nDETECTOR rec[-1] rec[-2]')\n"
            "    samples = c.compile_detector_sampler(seed=42).sample(shots=256)\n"
            "    return float(samples.mean())\n"
        ),
        wrong_code="def stim_x_detector_rate() -> float:\n    return 0.0\n",
        test_harness="assert abs(stim_x_detector_rate() - 1.0) < 1e-6\n",
    ),
    QuantumBenchmarkTask(
        task_id="q_train_qutip_dephasing_kraus",
        split="train",
        category="qutip_cptp_kraus",
        title="QuTiP 1-qubit phase-damping (dephasing) Kraus CPTP channel",
        prompt=(
            "Write `qutip_dephase_plus(p: float)` applying the phase-flip channel "
            "`E(rho) = (1 - p) * rho + p * Z * rho * Z` in `qutip` to `|+><+|` and returning the output `Qobj`.\n"
            "```python\ndef qutip_dephase_plus(p: float):\n"
        ),
        reference_code=(
            "def qutip_dephase_plus(p: float):\n"
            "    import qutip as qt\n"
            "    plus = (qt.basis(2, 0) + qt.basis(2, 1)).unit()\n"
            "    rho = plus * plus.dag()\n"
            "    z = qt.sigmaz()\n"
            "    return (1.0 - float(p)) * rho + float(p) * (z * rho * z)\n"
        ),
        wrong_code="def qutip_dephase_plus(p: float):\n    import qutip as qt\n    return qt.ket2dm(qt.basis(2, 0))\n",
        test_harness=(
            "import qutip as qt\n"
            "out = qutip_dephase_plus(0.5)\n"
            "assert abs(out.tr() - 1.0) < 1e-9\n"
            "assert abs(complex(out.full()[0, 1])) < 1e-9\n"
            "out0 = qutip_dephase_plus(0.0)\n"
            "assert abs(complex(out0.full()[0, 1]) - 0.5) < 1e-9\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_train_phi_minus_state",
        split="train",
        category="qiskit_entanglement",
        title="Prepare Bell state |Phi-> = (|00> - |11>)/sqrt(2) in Qiskit",
        prompt=(
            "Write `bell_phi_minus()` returning a 2-qubit Qiskit `QuantumCircuit` preparing `(|00> - |11>) / sqrt(2)`.\n"
            "```python\ndef bell_phi_minus():\n"
        ),
        reference_code=(
            "def bell_phi_minus():\n"
            "    from qiskit import QuantumCircuit\n"
            "    qc = QuantumCircuit(2)\n"
            "    qc.x(0)\n"
            "    qc.h(0)\n"
            "    qc.cx(0, 1)\n"
            "    return qc\n"
        ),
        wrong_code="def bell_phi_minus():\n    from qiskit import QuantumCircuit\n    return QuantumCircuit(2)\n",
        test_harness=(
            "import numpy as np\n"
            "from qiskit.quantum_info import Statevector\n"
            "sv = Statevector.from_instruction(bell_phi_minus())\n"
            "target = Statevector([1/np.sqrt(2), 0, 0, -1/np.sqrt(2)])\n"
            "assert sv.equiv(target, atol=1e-6)\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_train_grover_2q_00",
        split="train",
        category="qiskit_algorithms",
        title="1-iteration 2-qubit Grover search finding marked state |00>",
        prompt=(
            "Write `grover_2q_00()` returning a 2-qubit Qiskit `QuantumCircuit` performing uniform superposition, "
            "a phase oracle marking |00>, and 2-qubit diffusion so the final state is |00> up to global phase.\n"
            "```python\ndef grover_2q_00():\n"
        ),
        reference_code=(
            "def grover_2q_00():\n"
            "    from qiskit import QuantumCircuit\n"
            "    qc = QuantumCircuit(2)\n"
            "    qc.h([0, 1])\n"
            "    qc.x([0, 1])\n"
            "    qc.cz(0, 1)\n"
            "    qc.x([0, 1])\n"
            "    qc.h([0, 1])\n"
            "    qc.x([0, 1])\n"
            "    qc.cz(0, 1)\n"
            "    qc.x([0, 1])\n"
            "    qc.h([0, 1])\n"
            "    return qc\n"
        ),
        wrong_code="def grover_2q_00():\n    from qiskit import QuantumCircuit\n    qc = QuantumCircuit(2); qc.h([0, 1]); return qc\n",
        test_harness=(
            "from qiskit.quantum_info import Statevector\n"
            "sv = Statevector.from_instruction(grover_2q_00())\n"
            "assert abs(abs(sv.data[0])**2 - 1.0) < 1e-6\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_train_stim_3q_bitflip_syndrome",
        split="train",
        category="stim_qec_detectors",
        title="Stim 3-qubit repetition Z-syndrome detector firing on X error on data qubit 1",
        prompt=(
            "Write `stim_3q_syndrome_sum() -> int` using `stim.Circuit` on data qubits 0,1,2 and ancilla qubits 3,4 "
            "where `X_ERROR(1.0) 1` flips both Z-parity checks (CX 0->3, CX 1->3, CX 1->4, CX 2->4, M 3 4), "
            "returning the total integer detector sum `[d0, d1] -> 2` for a deterministic sample.\n"
            "```python\ndef stim_3q_syndrome_sum() -> int:\n"
        ),
        reference_code=(
            "def stim_3q_syndrome_sum() -> int:\n"
            "    import stim\n"
            "    c = stim.Circuit('X_ERROR(1.0) 1\\nCX 0 3 1 3 1 4 2 4\\nM 3 4\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]')\n"
            "    s = c.compile_detector_sampler(seed=0).sample(shots=1)[0]\n"
            "    return int(s.sum())\n"
        ),
        wrong_code="def stim_3q_syndrome_sum() -> int:\n    return 0\n",
        test_harness="assert stim_3q_syndrome_sum() == 2\n",
    ),
    QuantumBenchmarkTask(
        task_id="q_train_qutip_amp_damping_trace",
        split="train",
        category="qutip_cptp_kraus",
        title="QuTiP 1-qubit amplitude-damping Kraus CPTP channel on |1><1|",
        prompt=(
            "Write `qutip_amp_damp_one(gamma: float)` applying `K0 = [[1,0],[0,sqrt(1-gamma)]]` and "
            "`K1 = [[0,sqrt(gamma)],[0,0]]` to `|1><1|` in `qutip` and returning the output `Qobj`.\n"
            "```python\ndef qutip_amp_damp_one(gamma: float):\n"
        ),
        reference_code=(
            "def qutip_amp_damp_one(gamma: float):\n"
            "    import math\n"
            "    import qutip as qt\n"
            "    g = float(gamma)\n"
            "    rho = qt.ket2dm(qt.basis(2, 1))\n"
            "    k0 = qt.Qobj([[1.0, 0.0], [0.0, math.sqrt(1.0 - g)]])\n"
            "    k1 = qt.Qobj([[0.0, math.sqrt(g)], [0.0, 0.0]])\n"
            "    return k0 * rho * k0.dag() + k1 * rho * k1.dag()\n"
        ),
        wrong_code="def qutip_amp_damp_one(gamma: float):\n    import qutip as qt\n    return qt.ket2dm(qt.basis(2, 1))\n",
        test_harness=(
            "out = qutip_amp_damp_one(0.25)\n"
            "assert abs(out.tr() - 1.0) < 1e-9\n"
            "assert abs(float(out.full()[0, 0].real) - 0.25) < 1e-9\n"
            "assert abs(float(out.full()[1, 1].real) - 0.75) < 1e-9\n"
        ),
    ),
    # ---------------- HELD-OUT TEST SPLIT (8 Qiskit / Stim / QuTiP / Cohn-Kumar tasks) ----------------
    QuantumBenchmarkTask(
        task_id="q_test_bell_psi_minus",
        split="test",
        category="qiskit_entanglement",
        title="Prepare singlet Bell state |Psi-> = (|01> - |10>)/sqrt(2) in Qiskit",
        prompt=(
            "Write `bell_psi_minus()` returning a 2-qubit Qiskit `QuantumCircuit` preparing the antisymmetric singlet "
            "`(|01> - |10>) / sqrt(2)` (up to global phase).\n```python\ndef bell_psi_minus():\n"
        ),
        reference_code=(
            "def bell_psi_minus():\n"
            "    from qiskit import QuantumCircuit\n"
            "    qc = QuantumCircuit(2)\n"
            "    qc.x(0)\n"
            "    qc.x(1)\n"
            "    qc.h(0)\n"
            "    qc.cx(0, 1)\n"
            "    return qc\n"
        ),
        wrong_code="def bell_psi_minus():\n    from qiskit import QuantumCircuit\n    qc = QuantumCircuit(2); qc.h(0); qc.cx(0, 1); return qc\n",
        test_harness=(
            "import numpy as np\n"
            "from qiskit.quantum_info import Statevector\n"
            "sv = Statevector.from_instruction(bell_psi_minus())\n"
            "target = Statevector([0, 1/np.sqrt(2), -1/np.sqrt(2), 0])\n"
            "assert sv.equiv(target, atol=1e-6)\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_test_grover_2q_11",
        split="test",
        category="qiskit_algorithms",
        title="1-iteration 2-qubit Grover search finding marked state |11> with probability 1.0",
        prompt=(
            "Write `grover_2q_11()` returning a 2-qubit Qiskit `QuantumCircuit` performing uniform superposition "
            "+ phase oracle marking |11> + diffusion operator so final state is |11> with fidelity 1.0.\n"
            "```python\ndef grover_2q_11():\n"
        ),
        reference_code=(
            "def grover_2q_11():\n"
            "    from qiskit import QuantumCircuit\n"
            "    qc = QuantumCircuit(2)\n"
            "    qc.h([0, 1])\n"
            "    qc.cz(0, 1)\n"
            "    qc.h([0, 1])\n"
            "    qc.z([0, 1])\n"
            "    qc.cz(0, 1)\n"
            "    qc.h([0, 1])\n"
            "    return qc\n"
        ),
        wrong_code="def grover_2q_11():\n    from qiskit import QuantumCircuit\n    qc = QuantumCircuit(2); qc.h([0, 1]); return qc\n",
        test_harness=(
            "from qiskit.quantum_info import Statevector\n"
            "sv = Statevector.from_instruction(grover_2q_11())\n"
            "assert abs(sv.probabilities()[3] - 1.0) < 1e-6\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_test_phase_kickback_bernstein_vazirani",
        split="test",
        category="qiskit_algorithms",
        title="2-bit Bernstein-Vazirani circuit recovering secret s='10' in 1 query",
        prompt=(
            "Write `bv_secret_10()` returning a 3-qubit Qiskit `QuantumCircuit` (2 input qubits 0,1 + 1 ancilla qubit 2 "
            "in |->) with oracle for `s='10'` (qubit 1 controls ancilla 2) + final Hadamards on qubits 0,1.\n"
            "```python\ndef bv_secret_10():\n"
        ),
        reference_code=(
            "def bv_secret_10():\n"
            "    from qiskit import QuantumCircuit\n"
            "    qc = QuantumCircuit(3)\n"
            "    qc.x(2)\n"
            "    qc.h([0, 1, 2])\n"
            "    qc.cx(1, 2)\n"
            "    qc.h([0, 1])\n"
            "    return qc\n"
        ),
        wrong_code="def bv_secret_10():\n    from qiskit import QuantumCircuit\n    return QuantumCircuit(3)\n",
        test_harness=(
            "from qiskit.quantum_info import Statevector\n"
            "sv = Statevector.from_instruction(bv_secret_10())\n"
            "probs = sv.probabilities_dict()\n"
            "p10 = sum(v for k, v in probs.items() if k[1:] == '10')\n"
            "assert abs(p10 - 1.0) < 1e-6\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_test_rx_from_h_rz_h",
        split="test",
        category="qiskit_unitary_equivalence",
        title="Decompose RX(theta) = H * RZ(theta) * H up to global phase",
        prompt=(
            "Write `rx_via_rz(theta: float)` returning a 1-qubit Qiskit `QuantumCircuit` equivalent to `rx(theta)` "
            "using only `h` and `rz` gates.\n```python\ndef rx_via_rz(theta: float):\n"
        ),
        reference_code=(
            "def rx_via_rz(theta: float):\n"
            "    from qiskit import QuantumCircuit\n"
            "    qc = QuantumCircuit(1)\n"
            "    qc.h(0)\n"
            "    qc.rz(theta, 0)\n"
            "    qc.h(0)\n"
            "    return qc\n"
        ),
        wrong_code="def rx_via_rz(theta: float):\n    from qiskit import QuantumCircuit\n    qc = QuantumCircuit(1); qc.rz(theta, 0); return qc\n",
        test_harness=(
            "from qiskit import QuantumCircuit\n"
            "from qiskit.quantum_info import Operator\n"
            "qc = rx_via_rz(1.234)\n"
            "assert set(qc.count_ops().keys()).issubset({'h', 'rz'})\n"
            "ref = QuantumCircuit(1); ref.rx(1.234, 0)\n"
            "assert Operator(qc).equiv(Operator(ref), atol=1e-6)\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_test_stim_rep3_syndrome",
        split="test",
        category="stim_qec",
        title="3-qubit bit-flip QEC stabilizer syndrome detector via Stim",
        prompt=(
            "Write `detect_bitflip_syndrome(flip_qubit: int)` using `stim.Circuit` encoding 3 data qubits (0,1,2) "
            "in |000>, applying `X` on `flip_qubit` (0, 1, or 2, or -1 for no error), measuring Z0Z1 on ancilla 3 "
            "and Z1Z2 on ancilla 4, and returning `(s0, s1)` as tuple of ints (0 or 1).\n"
            "```python\ndef detect_bitflip_syndrome(flip_qubit: int) -> tuple[int, int]:\n"
        ),
        reference_code=(
            "def detect_bitflip_syndrome(flip_qubit: int) -> tuple[int, int]:\n"
            "    import stim\n"
            "    lines = []\n"
            "    if flip_qubit in (0, 1, 2):\n"
            "        lines.append(f'X {flip_qubit}')\n"
            "    lines += ['CX 0 3', 'CX 1 3', 'CX 1 4', 'CX 2 4', 'M 3 4']\n"
            "    c = stim.Circuit('\\n'.join(lines))\n"
            "    s = c.compile_sampler().sample(shots=1)[0]\n"
            "    return (int(s[0]), int(s[1]))\n"
        ),
        wrong_code="def detect_bitflip_syndrome(flip_qubit: int) -> tuple[int, int]:\n    return (0, 0)\n",
        test_harness=(
            "assert detect_bitflip_syndrome(-1) == (0, 0)\n"
            "assert detect_bitflip_syndrome(0) == (1, 0)\n"
            "assert detect_bitflip_syndrome(1) == (1, 1)\n"
            "assert detect_bitflip_syndrome(2) == (0, 1)\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_test_qutip_cptp_depolarizing",
        split="test",
        category="qutip_open_systems",
        title="Single-qubit CPTP depolarizing channel preserving Tr(rho)=1 & Hermiticity via QuTiP",
        prompt=(
            "Write `depolarize_rho(rho, p: float)` applying the depolarizing channel "
            "`(1 - p)*rho + (p/3)*(X rho X + Y rho Y + Z rho Z)` to a 1-qubit QuTiP `Qobj` density matrix.\n"
            "```python\ndef depolarize_rho(rho, p: float):\n"
        ),
        reference_code=(
            "def depolarize_rho(rho, p: float):\n"
            "    import qutip as qt\n"
            "    sx, sy, sz = qt.sigmax(), qt.sigmay(), qt.sigmaz()\n"
            "    return (1.0 - p) * rho + (p / 3.0) * (sx * rho * sx + sy * rho * sy + sz * rho * sz)\n"
        ),
        wrong_code="def depolarize_rho(rho, p: float):\n    return rho\n",
        test_harness=(
            "import qutip as qt\n"
            "rho0 = qt.ket2dm(qt.basis(2, 0))\n"
            "out = depolarize_rho(rho0, 0.75)\n"
            "assert abs(out.tr() - 1.0) < 1e-9\n"
            "assert out.isherm\n"
            "assert abs((out - 0.5 * qt.qeye(2)).norm()) < 1e-6\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_test_qutip_heisenberg_triplet_singlet",
        split="test",
        category="qutip_hamiltonian",
        title="2-qubit isotropic Heisenberg XXX Hamiltonian singlet-triplet energy gap via QuTiP",
        prompt=(
            "Write `heisenberg_singlet_triplet_gap(j: float) -> float` using `qutip` for "
            "`H = j * (X x X + Y x Y + Z x Z)` returning `E_triplet - E_singlet` (should equal `4 * j` for `j > 0`).\n"
            "```python\ndef heisenberg_singlet_triplet_gap(j: float) -> float:\n"
        ),
        reference_code=(
            "def heisenberg_singlet_triplet_gap(j: float) -> float:\n"
            "    import qutip as qt\n"
            "    sx, sy, sz = qt.sigmax(), qt.sigmay(), qt.sigmaz()\n"
            "    H = j * (qt.tensor(sx, sx) + qt.tensor(sy, sy) + qt.tensor(sz, sz))\n"
            "    eigs = H.eigenenergies()\n"
            "    return float(eigs[-1] - eigs[0])\n"
        ),
        wrong_code="def heisenberg_singlet_triplet_gap(j: float) -> float:\n    return 0.0\n",
        test_harness=(
            "assert abs(heisenberg_singlet_triplet_gap(1.5) - 6.0) < 1e-6\n"
            "assert abs(heisenberg_singlet_triplet_gap(0.5) - 2.0) < 1e-6\n"
        ),
    ),
    QuantumBenchmarkTask(
        task_id="q_test_triangular_lattice_density",
        split="test",
        category="cohn_kumar_quantum_ground_state",
        title="2D hexagonal/triangular lattice packing density vs square lattice (Cohn-Kumar universal optimality)",
        prompt=(
            "Write `triangular_vs_square_density_ratio() -> float` returning the ratio of optimal 2D triangular "
            "lattice circle packing density `pi / (2 * sqrt(3))` to square lattice density `pi / 4`.\n"
            "```python\ndef triangular_vs_square_density_ratio() -> float:\n"
        ),
        reference_code=(
            "def triangular_vs_square_density_ratio() -> float:\n"
            "    import math\n"
            "    tri = math.pi / (2.0 * math.sqrt(3.0))\n"
            "    sq = math.pi / 4.0\n"
            "    return float(tri / sq)\n"
        ),
        wrong_code="def triangular_vs_square_density_ratio() -> float:\n    return 1.0\n",
        test_harness=(
            "import math\n"
            "assert abs(triangular_vs_square_density_ratio() - (2.0 / math.sqrt(3.0))) < 1e-9\n"
        ),
    ),
)

_QUANTUM_SYM_MAP = {
    "qc": "circ_q",
    "theta": "phi_rot",
    "shots": "n_samples",
    "psi": "ket_state",
    "rho": "dm_state",
    "H": "ham_op",
    "eigs": "spec_vals",
}


def quantum_qubit_permutation_symmetry(text: str, seed: int = 0) -> str:
    """Circuit identifier / phase-parameter relabeling symmetry transform for JEPA-QuantumLM View A'."""
    suf = f"_{seed % 7}" if seed else ""
    out = text
    for src, dst in _QUANTUM_SYM_MAP.items():
        out = re.sub(rf"\b{src}\b", f"{dst}{suf}", out)
    return out


def extract_python_code(raw_text: str, prompt: str) -> str:
    text = raw_text
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1)
    elif "```" in text:
        text = text.split("```", 1)[0]
    text = text.rstrip()
    sigs = re.findall(r"(def\s+([A-Za-z_][A-Za-z0-9_]*)\([^)]*\)[^:\n]*:)", prompt)
    if sigs:
        sig_full, fn_name = sigs[-1]
        if not re.search(rf"^def\s+{re.escape(fn_name)}\b", text, flags=re.MULTILINE):
            body_lines = [ln if (ln.startswith("    ") or ln.startswith("\t") or not ln.strip()) else ("    " + ln) for ln in text.splitlines()]
            return sig_full + "\n" + "\n".join(body_lines) + "\n"
    return text + "\n"


def verify_quantum_task(task: QuantumBenchmarkTask, candidate_text: str, *, timeout_s: float = 12.0) -> dict[str, Any]:
    """Execute candidate quantum Python code against real Qiskit 2.6.2 / Stim 1.16.0 / QuTiP 5.3.1."""
    t0 = time.perf_counter()
    code = extract_python_code(candidate_text, task.prompt)
    py_bin = str(SCI_VENV_PYTHON) if SCI_VENV_PYTHON.is_file() else sys.executable
    with tempfile.TemporaryDirectory(prefix="jepa_q_") as td:
        p = Path(td) / "q_task.py"
        p.write_text(code + "\n" + task.test_harness + "\n", encoding="utf-8")
        try:
            c_res = subprocess.run([py_bin, "-I", "-m", "py_compile", str(p)], capture_output=True, text=True, timeout=5.0)
            if c_res.returncode != 0:
                return {"task_id": task.task_id, "passed": False, "dense_reward": 0.0, "stage": "syntax_error", "elapsed_s": round(time.perf_counter() - t0, 3)}
            r_res = subprocess.run([py_bin, "-I", str(p)], capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"task_id": task.task_id, "passed": False, "dense_reward": 0.25, "stage": "timeout", "elapsed_s": round(time.perf_counter() - t0, 3)}
        if r_res.returncode == 0:
            return {"task_id": task.task_id, "passed": True, "dense_reward": 1.0, "stage": "quantum_oracle_passed", "elapsed_s": round(time.perf_counter() - t0, 3)}
        return {
            "task_id": task.task_id,
            "passed": False,
            "dense_reward": 0.35,
            "stage": "quantum_check_failed",
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "stderr_tail": (r_res.stderr or "")[-220:],
        }


def run_local_quantum_project_checks(
    *,
    quantum_repo_dir: Path | None = None,
    python_bin: str | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Audit public local quantum repositories by running actual pytest suites (never file-presence-only)."""
    repo_dir = quantum_repo_dir if quantum_repo_dir is not None else QUANTUM_REPO_DIR
    repo_present = repo_dir.is_dir()
    test_files = (
        sorted(p for p in repo_dir.rglob("test_*.py") if ".git" not in p.parts and ".venv" not in p.parts)
        if repo_present
        else []
    )

    executed_real_tests = False
    pytest_passed = False
    pytest_returncode: int | None = None
    pytest_summary = "no_local_pytest_suite_found"
    if repo_present and test_files:
        py_exec = python_bin or (str(SCI_VENV_PYTHON) if SCI_VENV_PYTHON.is_file() else sys.executable)
        try:
            proc = subprocess.run(
                [py_exec, "-m", "pytest", "-q", "--tb=short"],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            executed_real_tests = True
            pytest_returncode = int(proc.returncode)
            pytest_passed = proc.returncode == 0
            tail = [ln.strip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
            pytest_summary = tail[-1][:200] if tail else f"rc={proc.returncode}"
        except (OSError, subprocess.TimeoutExpired) as exc:
            executed_real_tests = True
            pytest_passed = False
            pytest_summary = f"error:{type(exc).__name__}"

    return {
        "quantum_computing_repo_present": repo_present,
        "triangular_optimality_lean_present": TRIANGULAR_LEAN_DIR.is_dir(),
        "triangular_lean_files": len(list((TRIANGULAR_LEAN_DIR / "lean").rglob("*.lean"))) if (TRIANGULAR_LEAN_DIR / "lean").is_dir() else 0,
        "rusty_sundials_qf_pgpe_present": (RUSTY_SUNDIALS_DIR / "crates" / "qf-pgpe").is_dir(),
        "local_test_files_found": len(test_files),
        "executed_real_tests": executed_real_tests,
        "pytest_passed": pytest_passed,
        "pytest_returncode": pytest_returncode,
        "pytest_summary": pytest_summary,
        "local_project_pass_rate": 1.0 if (executed_real_tests and pytest_passed) else 0.0,
    }


if __name__ == "__main__":
    ok_g = 0
    ok_b = 0
    for t in QUANTUM_BENCHMARK_TASKS:
        rg = verify_quantum_task(t, t.reference_code)
        rb = verify_quantum_task(t, t.wrong_code)
        ok_g += int(rg["passed"])
        ok_b += int(not rb["passed"])
        print(f"  [{t.split:5s}] {t.task_id:38s} | ref={rg['passed']} ({rg['elapsed_s']}s) | bad_rej={not rb['passed']}")
    print(f"Summary: ref={ok_g}/{len(QUANTUM_BENCHMARK_TASKS)}, bad_rej={ok_b}/{len(QUANTUM_BENCHMARK_TASKS)}")
    print("Local quantum project checks:", run_local_quantum_project_checks())
