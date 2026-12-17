# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Expanded B2 Quantum Computing task bank (24 independent pure-NumPy tasks: 12 val + 12 test).

Addresses two QuantumLM audit findings:
  1. Zero file-presence points: every task runs real deterministic linear-algebra / quantum-info
     assertions (unitarity, trace preservation, entanglement entropy, Bloch vector, Kraus sum,
     syndrome decoding, fidelity, concurrence, QFT, Grover diffusion).
  2. Pure `numpy` execution: runs on CPU CI without optional `qiskit`/`stim`/`qutip`, while adding
     12 disjoint `val` tasks and 12 disjoint `test` tasks (24 new independent task clusters) so
     cluster-bootstrap honest AUROC CIs tighten cleanly and validation cannot overfit 2 tasks.

Uses the exact `QuantumBenchmarkTask` dataclass schema from `scripts/quantumlm_oracle_verifier.py`.
"""

from __future__ import annotations

from pathlib import Path
import sys

_SCRIPTS = str(Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from quantumlm_oracle_verifier import QuantumBenchmarkTask  # noqa: E402


def _q(
    task_id: str,
    split: str,
    category: str,
    title: str,
    sig: str,
    desc: str,
    ref: str,
    wrong: str,
    harness: str,
) -> QuantumBenchmarkTask:
    prompt = f"Write `{sig}` using pure NumPy: {desc}\n```python\ndef {sig}:\n"
    return QuantumBenchmarkTask(
        task_id=task_id,
        split=split,
        category=category,
        title=title,
        prompt=prompt,
        reference_code=ref,
        wrong_code=wrong,
        test_harness=harness,
    )


QUANTUM_B2_TASKS: tuple[QuantumBenchmarkTask, ...] = (
    # ======================== VALIDATION SPLIT (12 tasks) ========================
    _q(
        "qb2_val_bell_psi_plus", "val", "entanglement", "Bell state |Psi+>",
        "bell_psi_plus_vec()", "return normalized 4-entry complex statevector (|01> + |10>)/sqrt(2).",
        "import numpy as np\ndef bell_psi_plus_vec():\n    return np.array([0.0, 1.0, 1.0, 0.0], dtype=complex) / np.sqrt(2.0)\n",
        "import numpy as np\ndef bell_psi_plus_vec():\n    return np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / np.sqrt(2.0)\n",
        "import numpy as np\nv = bell_psi_plus_vec()\nassert v.shape == (4,) and np.isclose(np.vdot(v, v).real, 1.0)\nassert np.allclose(v, [0, 1/np.sqrt(2), 1/np.sqrt(2), 0])\n",
    ),
    _q(
        "qb2_val_bell_psi_minus", "val", "entanglement", "Singlet Bell state |Psi->",
        "bell_psi_minus_vec()", "return normalized 4-entry complex singlet (|01> - |10>)/sqrt(2).",
        "import numpy as np\ndef bell_psi_minus_vec():\n    return np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / np.sqrt(2.0)\n",
        "import numpy as np\ndef bell_psi_minus_vec():\n    return np.array([1.0, 0.0, 0.0, -1.0], dtype=complex) / np.sqrt(2.0)\n",
        "import numpy as np\nv = bell_psi_minus_vec()\nassert np.allclose(v, [0, 1/np.sqrt(2), -1/np.sqrt(2), 0])\n",
    ),
    _q(
        "qb2_val_w_state_3q", "val", "entanglement", "3-qubit W state",
        "w_state_3q()", "return normalized 8-entry (|001> + |010> + |100>)/sqrt(3).",
        "import numpy as np\ndef w_state_3q():\n    v = np.zeros(8, dtype=complex)\n    v[[1, 2, 4]] = 1.0 / np.sqrt(3.0)\n    return v\n",
        "import numpy as np\ndef w_state_3q():\n    v = np.zeros(8, dtype=complex)\n    v[[1, 2, 4]] = 1.0 / 3.0\n    return v\n",
        "import numpy as np\nv = w_state_3q()\nassert v.shape == (8,) and np.isclose(np.vdot(v, v).real, 1.0)\nassert np.allclose(np.abs(v[[1, 2, 4]])**2, 1/3)\n",
    ),
    _q(
        "qb2_val_rx_gate", "val", "single_qubit_gates", "Single-qubit Rx(theta) rotation matrix",
        "gate_rx(theta: float)", "return 2x2 unitary exp(-i * theta/2 * X).",
        "import numpy as np\ndef gate_rx(theta: float):\n    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)\n    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)\n",
        "import numpy as np\ndef gate_rx(theta: float):\n    c, s = np.cos(theta), np.sin(theta)\n    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)\n",
        "import numpy as np\nu = gate_rx(np.pi)\nassert np.allclose(u.conj().T @ u, np.eye(2))\nassert np.allclose(u, [[0, -1j], [-1j, 0]])\n",
    ),
    _q(
        "qb2_val_ry_gate", "val", "single_qubit_gates", "Single-qubit Ry(theta) rotation matrix",
        "gate_ry(theta: float)", "return 2x2 unitary exp(-i * theta/2 * Y).",
        "import numpy as np\ndef gate_ry(theta: float):\n    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)\n    return np.array([[c, -s], [s, c]], dtype=complex)\n",
        "import numpy as np\ndef gate_ry(theta: float):\n    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)\n    return np.array([[c, s], [-s, c]], dtype=complex)\n",
        "import numpy as np\nu = gate_ry(np.pi / 2)\nassert np.allclose(u @ [1, 0], [1/np.sqrt(2), 1/np.sqrt(2)])\n",
    ),
    _q(
        "qb2_val_rz_gate", "val", "single_qubit_gates", "Single-qubit Rz(theta) rotation matrix",
        "gate_rz(theta: float)", "return 2x2 unitary diag(exp(-i*theta/2), exp(+i*theta/2)).",
        "import numpy as np\ndef gate_rz(theta: float):\n    return np.array([[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]], dtype=complex)\n",
        "import numpy as np\ndef gate_rz(theta: float):\n    return np.array([[np.exp(0.5j * theta), 0.0], [0.0, np.exp(-0.5j * theta)]], dtype=complex)\n",
        "import numpy as np\nu = gate_rz(np.pi / 2)\nassert np.allclose(u[0, 0], np.exp(-0.25j * np.pi)) and np.allclose(u[1, 1], np.exp(0.25j * np.pi))\n",
    ),
    _q(
        "qb2_val_t_gate_order", "val", "single_qubit_gates", "T gate diag(1, exp(i*pi/4))",
        "gate_t()", "return 2x2 complex T gate such that T^8 = I.",
        "import numpy as np\ndef gate_t():\n    return np.array([[1.0, 0.0], [0.0, np.exp(1j * np.pi / 4.0)]], dtype=complex)\n",
        "import numpy as np\ndef gate_t():\n    return np.array([[1.0, 0.0], [0.0, np.exp(1j * np.pi / 2.0)]], dtype=complex)\n",
        "import numpy as np\nt = gate_t()\nassert not np.allclose(np.linalg.matrix_power(t, 4), np.eye(2))\nassert np.allclose(np.linalg.matrix_power(t, 8), np.eye(2))\n",
    ),
    _q(
        "qb2_val_density_purity", "val", "density_matrices", "Purity Tr(rho^2) of density matrix",
        "state_purity(rho)", "return real scalar Tr(rho @ rho).",
        "import numpy as np\ndef state_purity(rho) -> float:\n    r = np.asarray(rho, dtype=complex)\n    return float(np.real(np.trace(r @ r)))\n",
        "import numpy as np\ndef state_purity(rho) -> float:\n    r = np.asarray(rho, dtype=complex)\n    return float(np.real(np.trace(r)))\n",
        "import numpy as np\nassert np.isclose(state_purity(np.eye(2) / 2), 0.5)\nassert np.isclose(state_purity(np.diag([1.0, 0.0])), 1.0)\n",
    ),
    _q(
        "qb2_val_partial_trace_b", "val", "density_matrices", "Partial trace over qubit B of 4x4 rho_AB",
        "partial_trace_b(rho_ab)", "return 2x2 reduced density matrix rho_A = Tr_B(rho_AB).",
        "import numpy as np\ndef partial_trace_b(rho_ab):\n    r = np.asarray(rho_ab, dtype=complex).reshape(2, 2, 2, 2)\n    return np.einsum('ijik->jk', r.transpose(1, 0, 3, 2))\n",
        "import numpy as np\ndef partial_trace_b(rho_ab):\n    r = np.asarray(rho_ab, dtype=complex).reshape(2, 2, 2, 2)\n    return np.einsum('ijik->jk', r)\n",
        "import numpy as np\npsi = np.kron([1, 0], [0, 1]).astype(complex)\nra = partial_trace_b(np.outer(psi, psi.conj()))\nassert np.allclose(ra, [[1, 0], [0, 0]])\nbell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)\nassert np.allclose(partial_trace_b(np.outer(bell, bell.conj())), 0.5 * np.eye(2))\n",
    ),
    _q(
        "qb2_val_pure_fidelity", "val", "density_matrices", "Pure-state fidelity |<psi|phi>|^2",
        "pure_state_fidelity(psi, phi)", "return float |<psi|phi>|^2 for normalized statevectors.",
        "import numpy as np\ndef pure_state_fidelity(psi, phi) -> float:\n    a = np.asarray(psi, dtype=complex)\n    b = np.asarray(phi, dtype=complex)\n    return float(np.abs(np.vdot(a, b)) ** 2)\n",
        "import numpy as np\ndef pure_state_fidelity(psi, phi) -> float:\n    a = np.asarray(psi, dtype=complex)\n    b = np.asarray(phi, dtype=complex)\n    return float(np.abs(np.vdot(a, b)))\n",
        "import numpy as np\np = np.array([1, 0], dtype=complex)\nq = np.array([1, 1j], dtype=complex) / np.sqrt(2)\nassert np.isclose(pure_state_fidelity(p, q), 0.5)\nassert np.isclose(pure_state_fidelity(q, q), 1.0)\n",
    ),
    _q(
        "qb2_val_bloch_vector", "val", "density_matrices", "Bloch vector (rx, ry, rz) of 1-qubit rho",
        "bloch_vector(rho)", "return 3-entry real array [Tr(rho X), Tr(rho Y), Tr(rho Z)].",
        "import numpy as np\ndef bloch_vector(rho):\n    r = np.asarray(rho, dtype=complex)\n    x = np.array([[0, 1], [1, 0]], dtype=complex)\n    y = np.array([[0, -1j], [1j, 0]], dtype=complex)\n    z = np.array([[1, 0], [0, -1]], dtype=complex)\n    return np.array([np.trace(r @ x).real, np.trace(r @ y).real, np.trace(r @ z).real], dtype=float)\n",
        "import numpy as np\ndef bloch_vector(rho):\n    r = np.asarray(rho, dtype=complex)\n    x = np.array([[0, 1], [1, 0]], dtype=complex)\n    y = np.array([[0, 1j], [-1j, 0]], dtype=complex)\n    z = np.array([[1, 0], [0, -1]], dtype=complex)\n    return np.array([np.trace(r @ x).real, np.trace(r @ y).real, np.trace(r @ z).real], dtype=float)\n",
        "import numpy as np\nplus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)\nassert np.allclose(bloch_vector(np.outer(plus_i, plus_i.conj())), [0, 1, 0])\n",
    ),
    _q(
        "qb2_val_pauli_commutator", "val", "operators", "Matrix commutator [A, B] = AB - BA",
        "commutator(a, b)", "return complex matrix A @ B - B @ A.",
        "import numpy as np\ndef commutator(a, b):\n    ma, mb = np.asarray(a, dtype=complex), np.asarray(b, dtype=complex)\n    return ma @ mb - mb @ ma\n",
        "import numpy as np\ndef commutator(a, b):\n    ma, mb = np.asarray(a, dtype=complex), np.asarray(b, dtype=complex)\n    return ma @ mb + mb @ ma\n",
        "import numpy as np\nx = np.array([[0, 1], [1, 0]], complex)\ny = np.array([[0, -1j], [1j, 0]], complex)\nz = np.array([[1, 0], [0, -1]], complex)\nassert np.allclose(commutator(x, y), 2j * z)\n",
    ),
    # ======================== HELD-OUT TEST SPLIT (12 tasks) ========================
    _q(
        "qb2_test_is_unitary", "test", "operators", "Unitarity check U^dagger U == I",
        "is_unitary(mat, atol: float = 1e-8)", "return True iff mat is square and U^H @ U equals I.",
        "import numpy as np\ndef is_unitary(mat, atol: float = 1e-8) -> bool:\n    u = np.asarray(mat, dtype=complex)\n    return u.ndim == 2 and u.shape[0] == u.shape[1] and bool(np.allclose(u.conj().T @ u, np.eye(u.shape[0]), atol=atol))\n",
        "import numpy as np\ndef is_unitary(mat, atol: float = 1e-8) -> bool:\n    u = np.asarray(mat, dtype=complex)\n    return u.ndim == 2 and u.shape[0] == u.shape[1] and bool(np.allclose(u.T @ u, np.eye(u.shape[0]), atol=atol))\n",
        "import numpy as np\ns = np.array([[1, 0], [0, 1j]], complex)\nassert is_unitary(s) is True\nassert is_unitary(np.array([[1, 1], [0, 1]], complex)) is False\n",
    ),
    _q(
        "qb2_test_is_cptp_kraus", "test", "channels", "Kraus trace-preservation check sum K_i^H K_i == I",
        "is_trace_preserving(kraus_ops, atol: float = 1e-8)", "return True iff sum_i K_i^dagger K_i == I.",
        "import numpy as np\ndef is_trace_preserving(kraus_ops, atol: float = 1e-8) -> bool:\n    ops = [np.asarray(k, dtype=complex) for k in kraus_ops]\n    if not ops:\n        return False\n    total = sum(k.conj().T @ k for k in ops)\n    return bool(np.allclose(total, np.eye(total.shape[0]), atol=atol))\n",
        "import numpy as np\ndef is_trace_preserving(kraus_ops, atol: float = 1e-8) -> bool:\n    ops = [np.asarray(k, dtype=complex) for k in kraus_ops]\n    total = sum(k @ k for k in ops)\n    return bool(np.allclose(total, np.eye(total.shape[0]), atol=atol))\n",
        "import numpy as np\ng = 0.3\nk0 = np.array([[1, 0], [0, np.sqrt(1 - g)]], complex)\nk1 = np.array([[0, np.sqrt(g)], [0, 0]], complex)\nassert is_trace_preserving([k0, k1]) is True\nassert is_trace_preserving([k0]) is False\n",
    ),
    _q(
        "qb2_test_amp_damping_channel", "test", "channels", "Amplitude-damping Kraus channel action",
        "apply_amplitude_damping(rho, gamma: float)", "return K0 rho K0^H + K1 rho K1^H for 0 <= gamma <= 1.",
        "import numpy as np\ndef apply_amplitude_damping(rho, gamma: float):\n    r = np.asarray(rho, dtype=complex)\n    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=complex)\n    k1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)\n    return k0 @ r @ k0.conj().T + k1 @ r @ k1.conj().T\n",
        "import numpy as np\ndef apply_amplitude_damping(rho, gamma: float):\n    r = np.asarray(rho, dtype=complex)\n    return (1.0 - gamma) * r + gamma * np.eye(2) / 2.0\n",
        "import numpy as np\nexcited = np.array([[0, 0], [0, 1]], complex)\nout = apply_amplitude_damping(excited, 1.0)\nassert np.allclose(out, [[1, 0], [0, 0]])\nassert np.isclose(np.trace(apply_amplitude_damping(excited, 0.4)), 1.0)\n",
    ),
    _q(
        "qb2_test_depolarizing_channel", "test", "channels", "Single-qubit depolarizing channel",
        "apply_depolarizing(rho, p: float)", "return (1-p)*rho + (p/2)*I.",
        "import numpy as np\ndef apply_depolarizing(rho, p: float):\n    r = np.asarray(rho, dtype=complex)\n    return (1.0 - p) * r + (p / 2.0) * np.eye(2, dtype=complex)\n",
        "import numpy as np\ndef apply_depolarizing(rho, p: float):\n    r = np.asarray(rho, dtype=complex)\n    return (1.0 - p) * r + p * np.eye(2, dtype=complex)\n",
        "import numpy as np\nzero = np.diag([1.0, 0.0])\nassert np.allclose(apply_depolarizing(zero, 1.0), 0.5 * np.eye(2))\nassert np.isclose(np.trace(apply_depolarizing(zero, 0.3)), 1.0)\n",
    ),
    _q(
        "qb2_test_qft_matrix", "test", "algorithms", "n-qubit Quantum Fourier Transform unitary matrix",
        "qft_matrix(n_qubits: int)", "return 2^n x 2^n unitary with entry (j,k) = exp(2*pi*i*j*k/N)/sqrt(N).",
        "import numpy as np\ndef qft_matrix(n_qubits: int):\n    dim = 1 << int(n_qubits)\n    idx = np.arange(dim)\n    return np.exp(2j * np.pi * np.outer(idx, idx) / dim) / np.sqrt(dim)\n",
        "import numpy as np\ndef qft_matrix(n_qubits: int):\n    dim = 1 << int(n_qubits)\n    idx = np.arange(dim)\n    return np.exp(2j * np.pi * np.outer(idx, idx) / dim) / dim\n",
        "import numpy as np\nq = qft_matrix(3)\nassert q.shape == (8, 8) and np.allclose(q.conj().T @ q, np.eye(8))\nassert np.allclose(q[0], 1.0 / np.sqrt(8))\n",
    ),
    _q(
        "qb2_test_grover_diffusion", "test", "algorithms", "Grover diffusion operator 2|s><s| - I",
        "grover_diffusion(n_qubits: int)", "return 2^n x 2^n unitary 2|s><s| - I where |s> is uniform.",
        "import numpy as np\ndef grover_diffusion(n_qubits: int):\n    dim = 1 << int(n_qubits)\n    return (2.0 / dim) * np.ones((dim, dim), dtype=complex) - np.eye(dim, dtype=complex)\n",
        "import numpy as np\ndef grover_diffusion(n_qubits: int):\n    dim = 1 << int(n_qubits)\n    return (1.0 / dim) * np.ones((dim, dim), dtype=complex) - np.eye(dim, dtype=complex)\n",
        "import numpy as np\nd = grover_diffusion(2)\ns = np.ones(4) / 2.0\nassert np.allclose(d.conj().T @ d, np.eye(4)) and np.allclose(d @ s, s)\n",
    ),
    _q(
        "qb2_test_vn_entropy_bits", "test", "entropy", "Von Neumann entropy S(rho) in bits",
        "von_neumann_entropy_bits(rho)", "return -sum lambda_i log2(lambda_i) for Hermitian PSD rho.",
        "import numpy as np\ndef von_neumann_entropy_bits(rho) -> float:\n    vals = np.linalg.eigvalsh(np.asarray(rho, dtype=complex))\n    vals = vals[vals > 1e-12]\n    return float(-np.sum(vals * np.log2(vals)))\n",
        "import numpy as np\ndef von_neumann_entropy_bits(rho) -> float:\n    vals = np.linalg.eigvalsh(np.asarray(rho, dtype=complex))\n    vals = vals[vals > 1e-12]\n    return float(-np.sum(vals * np.log(vals)))\n",
        "import numpy as np\nassert np.isclose(von_neumann_entropy_bits(0.5 * np.eye(2)), 1.0)\nassert np.isclose(von_neumann_entropy_bits(np.diag([1.0, 0.0])), 0.0)\n",
    ),
    _q(
        "qb2_test_concurrence_2q", "test", "entanglement", "Concurrence 2*|a00*a11 - a01*a10| of 2-qubit pure state",
        "pure_2q_concurrence(psi)", "return concurrence in [0, 1] for normalized 4-entry state.",
        "import numpy as np\ndef pure_2q_concurrence(psi) -> float:\n    a = np.asarray(psi, dtype=complex)\n    return float(2.0 * np.abs(a[0] * a[3] - a[1] * a[2]))\n",
        "import numpy as np\ndef pure_2q_concurrence(psi) -> float:\n    a = np.asarray(psi, dtype=complex)\n    return float(np.abs(a[0] * a[3] - a[1] * a[2]))\n",
        "import numpy as np\nassert np.isclose(pure_2q_concurrence([1/np.sqrt(2), 0, 0, 1/np.sqrt(2)]), 1.0)\nassert np.isclose(pure_2q_concurrence([1, 0, 0, 0]), 0.0)\n",
    ),
    _q(
        "qb2_test_toffoli_matrix", "test", "multi_qubit_gates", "3-qubit Toffoli (CCX) unitary matrix",
        "toffoli_matrix()", "return 8x8 permutation matrix flipping bit 0 iff bits 2 and 1 are 1.",
        "import numpy as np\ndef toffoli_matrix():\n    m = np.eye(8, dtype=complex)\n    m[[6, 7], :] = m[[7, 6], :]\n    return m\n",
        "import numpy as np\ndef toffoli_matrix():\n    m = np.eye(8, dtype=complex)\n    m[[5, 7], :] = m[[7, 5], :]\n    return m\n",
        "import numpy as np\nt = toffoli_matrix()\nassert np.allclose(t @ t, np.eye(8))\ne6 = np.zeros(8); e6[6] = 1.0\ne7 = np.zeros(8); e7[7] = 1.0\nassert np.allclose(t @ e6, e7) and np.allclose(t @ e7, e6)\n",
    ),
    _q(
        "qb2_test_bitflip_syndrome", "test", "qec", "3-qubit bit-flip code syndrome decoder",
        "decode_3q_bitflip_syndrome(z0z1: int, z1z2: int)", "given parity outcomes in {+1, -1}, return flipped qubit index 0,1,2 or -1 if none.",
        "def decode_3q_bitflip_syndrome(z0z1: int, z1z2: int) -> int:\n    table = {(1, 1): -1, (-1, 1): 0, (-1, -1): 1, (1, -1): 2}\n    return table[(int(z0z1), int(z1z2))]\n",
        "def decode_3q_bitflip_syndrome(z0z1: int, z1z2: int) -> int:\n    table = {(1, 1): -1, (-1, 1): 2, (-1, -1): 1, (1, -1): 0}\n    return table[(int(z0z1), int(z1z2))]\n",
        "assert decode_3q_bitflip_syndrome(1, 1) == -1\nassert decode_3q_bitflip_syndrome(-1, 1) == 0\nassert decode_3q_bitflip_syndrome(-1, -1) == 1\nassert decode_3q_bitflip_syndrome(1, -1) == 2\n",
    ),
    _q(
        "qb2_test_zz_expectation", "test", "operators", "Expectation value <psi| Z tensor Z |psi>",
        "expect_zz(psi)", "return real expectation value <psi| (Z x Z) |psi>.",
        "import numpy as np\ndef expect_zz(psi) -> float:\n    v = np.asarray(psi, dtype=complex)\n    zz = np.diag([1.0, -1.0, -1.0, 1.0])\n    return float(np.real(np.vdot(v, zz @ v)))\n",
        "import numpy as np\ndef expect_zz(psi) -> float:\n    v = np.asarray(psi, dtype=complex)\n    zz = np.diag([1.0, 1.0, -1.0, -1.0])\n    return float(np.real(np.vdot(v, zz @ v)))\n",
        "import numpy as np\nassert np.isclose(expect_zz([1/np.sqrt(2), 0, 0, 1/np.sqrt(2)]), 1.0)\nassert np.isclose(expect_zz([0, 1/np.sqrt(2), 1/np.sqrt(2), 0]), -1.0)\n",
    ),
    _q(
        "qb2_test_trace_distance", "test", "density_matrices", "Trace distance 0.5 * ||rho - sigma||_1",
        "trace_distance(rho, sigma)", "return real trace distance 0.5 * sum(|eigvals(rho - sigma)|).",
        "import numpy as np\ndef trace_distance(rho, sigma) -> float:\n    diff = np.asarray(rho, dtype=complex) - np.asarray(sigma, dtype=complex)\n    vals = np.linalg.eigvalsh(0.5 * (diff + diff.conj().T))\n    return float(0.5 * np.sum(np.abs(vals)))\n",
        "import numpy as np\ndef trace_distance(rho, sigma) -> float:\n    diff = np.asarray(rho, dtype=complex) - np.asarray(sigma, dtype=complex)\n    return float(0.5 * np.linalg.norm(diff, ord='fro'))\n",
        "import numpy as np\na = np.diag([1.0, 0.0])\nb = np.diag([0.0, 1.0])\nassert np.isclose(trace_distance(a, b), 1.0)\nassert np.isclose(trace_distance(a, 0.5 * np.eye(2)), 0.5)\n",
    ),
)
