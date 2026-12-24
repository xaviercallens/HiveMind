# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Junior companion first test: 40 NEW quantum requests with automatic oracles (frozen set, see the pre-registration).

Derived from the owner's repository xaviercallens/SocrateAI-Scientific-QuantumComputing (branch worktree-qc-stream1-prep,
commit 8180e95ffbe7992ec92ebd86becf387462ab0d64; ``source`` of each task names the file and symbol). Every task is
STDLIB-ONLY: the GWAYA sandbox runs ``/usr/bin/python3 -I -S`` where numpy, qiskit, stim and qutip are not importable,
so library-style tasks would be rejected by construction. The libraries are used only by :func:`cross_checks`, which
re-derives the reference values (Qiskit Statevector/Operator, Stim tableaux and sampling, QuTiP, numpy FFT, or the
repo's own functions).

Each task: ``visible_assert`` (shown to the generator, also in ``hidden_asserts``), ``hidden_asserts`` (the oracle; the
expected values were produced by running ``reference_code``), ``reference_code`` (positive control, must pass all) and
``wrong_code`` (negative control, a near-miss that passes the visible assert and fails at least one hidden assert).
"""

from __future__ import annotations

from typing import Any

TASKS: list[dict[str, Any]] = [{'task_id': 'jq_single_qubit_state',
  'domain': 'quantum',
  'entry_point': 'single_qubit_state',
  'prompt': 'Write `single_qubit_state(gates)`. Start from the qubit state |0> and apply the gates of the list '
            '`gates` in order (first element first). Gate names are "H", "X", "Y", "Z", "S", "SDG" (S-dagger) and '
            '"T", with their standard matrices. Return the final state as a tuple `(a0, a1)` of two complex '
            'amplitudes (no global phase removed). Use only the Python standard library.',
  'visible_assert': 'assert (lambda r: len(r) == 2 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                    "[(0.7071067811865475+0j), (0.7071067811865475+0j)])))(single_qubit_state(['H']))",
  'hidden_asserts': ['assert (lambda r: len(r) == 2 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     "[(0.7071067811865475+0j), (0.7071067811865475+0j)])))(single_qubit_state(['H']))",
                     'assert (lambda r: len(r) == 2 and all(abs(a - b) < 1e-6 for a, b in zip(r, [(1+0j), '
                     '0j])))(single_qubit_state([]))',
                     'assert (lambda r: len(r) == 2 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0j, '
                     "(1+0j)])))(single_qubit_state(['X']))",
                     'assert (lambda r: len(r) == 2 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     "[(0.7071067811865475+0j), 0.7071067811865475j])))(single_qubit_state(['H', 'S']))",
                     'assert (lambda r: len(r) == 2 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[(0.4999999999999999-0.4999999999999999j), '
                     "(0.4999999999999999+0.4999999999999999j)])))(single_qubit_state(['H', 'SDG', 'H']))",
                     'assert (lambda r: len(r) == 2 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[(0.8535533905932736+0.3535533905932737j), '
                     "(0.14644660940672616-0.3535533905932737j)])))(single_qubit_state(['H', 'T', 'H']))",
                     'assert (lambda r: len(r) == 2 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0j, '
                     "1j])))(single_qubit_state(['Y']))",
                     'assert (lambda r: len(r) == 2 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0j, '
                     "1j])))(single_qubit_state(['X', 'S']))",
                     'assert (lambda r: len(r) == 2 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0j, '
                     "(0.9999999999999998+0j)])))(single_qubit_state(['H', 'Z', 'H']))"],
  'reference_code': 'import cmath\n'
                    'import math\n'
                    '\n'
                    '\n'
                    'def single_qubit_state(gates):\n'
                    '    s = 1 / math.sqrt(2)\n'
                    '    m = {"H": ((s, s), (s, -s)), "X": ((0, 1), (1, 0)), "Y": ((0, -1j), (1j, 0)), "Z": ((1, 0), '
                    '(0, -1)),\n'
                    '         "S": ((1, 0), (0, 1j)), "SDG": ((1, 0), (0, -1j)), "T": ((1, 0), (0, cmath.exp(1j * '
                    'math.pi / 4)))}\n'
                    '    a, b = 1 + 0j, 0j\n'
                    '    for g in gates:\n'
                    '        (p, q), (r, t) = m[g]\n'
                    '        a, b = p * a + q * b, r * a + t * b\n'
                    '    return (complex(a), complex(b))\n',
  'wrong_code': 'import cmath\n'
                'import math\n'
                '\n'
                '\n'
                'def single_qubit_state(gates):\n'
                '    s = 1 / math.sqrt(2)\n'
                '    m = {"H": ((s, s), (s, -s)), "X": ((0, 1), (1, 0)), "Y": ((0, -1j), (1j, 0)), "Z": ((1, 0), (0, '
                '-1)),\n'
                '         "S": ((1, 0), (0, -1j)), "SDG": ((1, 0), (0, 1j)), "T": ((1, 0), (0, cmath.exp(1j * '
                'math.pi / 4)))}\n'
                '    a, b = 1 + 0j, 0j\n'
                '    for g in gates:\n'
                '        (p, q), (r, t) = m[g]\n'
                '        a, b = p * a + q * b, r * a + t * b\n'
                '    return (complex(a), complex(b))\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': 'run_tutorial_2_rz_oscillations (single-qubit gate sequences)'},
  'oracle': {'kind': 'statevector', 'note': 'Qiskit Statevector of the same gate list'}},
 {'task_id': 'jq_bloch_coordinates',
  'domain': 'quantum',
  'entry_point': 'bloch_coordinates',
  'prompt': 'Write `bloch_coordinates(a0, a1)` for a normalised single-qubit pure state a0|0> + a1|1> (complex '
            'amplitudes). Return the Bloch vector `(x, y, z)` = (<X>, <Y>, <Z>) as three floats. Use only the Python '
            'standard library.',
  'visible_assert': 'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.0, 0.0, '
                    '1.0])))(bloch_coordinates(1, 0))',
  'hidden_asserts': ['assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.0, 0.0, '
                     '1.0])))(bloch_coordinates(1, 0))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.0, 0.0, '
                     '-1.0])))(bloch_coordinates(0, 1))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[1.0000000000000002, 0.0, 0.0])))(bloch_coordinates(0.7071067811865476, 0.7071067811865476))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.0, '
                     '1.0000000000000002, 0.0])))(bloch_coordinates(0.7071067811865476, 0.7071067811865476j))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.0, '
                     '-1.0000000000000002, 0.0])))(bloch_coordinates(0.7071067811865476, -0.7071067811865476j))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.0, 0.96, '
                     '-0.28000000000000014])))(bloch_coordinates(0.6, 0.8j))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [-0.96, 0.0, '
                     '0.28000000000000014])))(bloch_coordinates(0.8, -0.6))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.576, 0.768, '
                     '-0.28000000000000014])))(bloch_coordinates((0.6+0j), (0.48+0.64j)))'],
  'reference_code': 'def bloch_coordinates(a0, a1):\n'
                    '    a0, a1 = complex(a0), complex(a1)\n'
                    '    c = a0.conjugate() * a1\n'
                    '    return (2 * c.real, 2 * c.imag, abs(a0) ** 2 - abs(a1) ** 2)\n',
  'wrong_code': 'def bloch_coordinates(a0, a1):\n'
                '    a0, a1 = complex(a0), complex(a1)\n'
                '    c = a0.conjugate() * a1\n'
                '    return (2 * c.real, -2 * c.imag, abs(a0) ** 2 - abs(a1) ** 2)\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_eth25_wigner_tomography_challenge.py',
             'symbol': 'single-mode state characterisation (qubit Bloch picture)'},
  'oracle': {'kind': 'statevector', 'note': 'QuTiP expect(sigmax/sigmay/sigmaz) on the ket'}},
 {'task_id': 'jq_ramsey_p1',
  'domain': 'quantum',
  'entry_point': 'ramsey_p1',
  'prompt': 'Write `ramsey_p1(theta)`. A qubit starts in |0>, gets a Hadamard, then RZ(theta) = diag(exp(-i '
            'theta/2), exp(i theta/2)), then a second Hadamard. Return the probability of measuring 1 as a float. '
            'Use only the Python standard library.',
  'visible_assert': 'assert abs(ramsey_p1(1.5707963267948966) - (0.4999999999999999)) < 1e-6',
  'hidden_asserts': ['assert abs(ramsey_p1(1.5707963267948966) - (0.4999999999999999)) < 1e-6',
                     'assert abs(ramsey_p1(0.0) - (0.0)) < 1e-6',
                     'assert abs(ramsey_p1(3.141592653589793) - (1.0)) < 1e-6',
                     'assert abs(ramsey_p1(0.3) - (0.02233175543719699)) < 1e-6',
                     'assert abs(ramsey_p1(2.0) - (0.7080734182735712)) < 1e-6',
                     'assert abs(ramsey_p1(-1.1) - (0.27320193928721137)) < 1e-6',
                     'assert abs(ramsey_p1(9.42477796076938) - (1.0)) < 1e-6'],
  'reference_code': 'import math\n\n\ndef ramsey_p1(theta):\n    return math.sin(theta / 2) ** 2\n',
  'wrong_code': 'import math\n\n\ndef ramsey_p1(theta):\n    return math.cos(theta / 2) ** 2\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': 'run_tutorial_2_rz_oscillations'},
  'oracle': {'kind': 'statevector', 'note': 'Qiskit Statevector of h, rz(theta), h'}},
 {'task_id': 'jq_bell_from_bits',
  'domain': 'quantum',
  'entry_point': 'bell_from_bits',
  'prompt': 'Write `bell_from_bits(x, z)`. On two qubits in |00>, apply H on qubit 0 and CNOT with control qubit 0 '
            'and target qubit 1; then apply X on qubit 0 if x == 1, then Z on qubit 0 if z == 1. Return the 4 '
            'amplitudes as a list of complex numbers in little-endian (Qiskit) order: index = b0 + 2*b1 where b0 is '
            'qubit 0. Use only the Python standard library.',
  'visible_assert': 'assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                    '[(0.7071067811865475+0j), 0j, 0j, (0.7071067811865475+0j)])))(bell_from_bits(0, 0))',
  'hidden_asserts': ['assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[(0.7071067811865475+0j), 0j, 0j, (0.7071067811865475+0j)])))(bell_from_bits(0, 0))',
                     'assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0j, '
                     '(0.7071067811865475+0j), (0.7071067811865475+0j), 0j])))(bell_from_bits(1, 0))',
                     'assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[(0.7071067811865475+0j), (-0-0j), 0j, (-0.7071067811865475-0j)])))(bell_from_bits(0, 1))',
                     'assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0j, '
                     '(-0.7071067811865475-0j), (0.7071067811865475+0j), (-0-0j)])))(bell_from_bits(1, 1))',
                     'assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0j, '
                     '(0.7071067811865475+0j), (0.7071067811865475+0j), 0j])))(bell_from_bits(True, False))',
                     'assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[(0.7071067811865475+0j), (-0-0j), 0j, (-0.7071067811865475-0j)])))(bell_from_bits(False, '
                     'True))'],
  'reference_code': 'import math\n'
                    '\n'
                    '\n'
                    'def bell_from_bits(x, z):\n'
                    '    s = 1 / math.sqrt(2)\n'
                    '    v = [complex(s), 0j, 0j, complex(s)]\n'
                    '    if x:\n'
                    '        v = [v[i ^ 1] for i in range(4)]\n'
                    '    if z:\n'
                    '        v = [(-a if i & 1 else a) for i, a in enumerate(v)]\n'
                    '    return v\n',
  'wrong_code': 'import math\n'
                '\n'
                '\n'
                'def bell_from_bits(x, z):\n'
                '    s = 1 / math.sqrt(2)\n'
                '    v = [complex(s), 0j, 0j, complex(s)]\n'
                '    if x:\n'
                '        v = [v[i ^ 1] for i in range(4)]\n'
                '    if z:\n'
                '        v = [(-a if i & 2 else a) for i, a in enumerate(v)]\n'
                '    return v\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': 'run_tutorial_5_teleportation_tomography (Bell-pair preparation)'},
  'oracle': {'kind': 'statevector', 'note': 'Qiskit Statevector of h(0), cx(0,1), x(0), z(0)'}},
 {'task_id': 'jq_ghz_ideal_counts',
  'domain': 'quantum',
  'entry_point': 'ghz_ideal_counts',
  'prompt': 'Write `ghz_ideal_counts(n, shots)` returning the ideal (noise-free, deterministic) histogram of '
            "measuring an n-qubit GHZ state (|0...0> + |1...1>)/sqrt(2) `shots` times: a dict with keys '0'*n and "
            "'1'*n. When shots is odd, the all-zeros outcome gets the extra shot. Use only the Python standard "
            'library.',
  'visible_assert': "assert ghz_ideal_counts(3, 1000) == {'000': 500, '111': 500}",
  'hidden_asserts': ["assert ghz_ideal_counts(3, 1000) == {'000': 500, '111': 500}",
                     "assert ghz_ideal_counts(1, 2) == {'0': 1, '1': 1}",
                     "assert ghz_ideal_counts(2, 7) == {'00': 4, '11': 3}",
                     "assert ghz_ideal_counts(4, 1) == {'0000': 1, '1111': 0}",
                     "assert ghz_ideal_counts(5, 1024) == {'00000': 512, '11111': 512}",
                     "assert ghz_ideal_counts(3, 999) == {'000': 500, '111': 499}",
                     "assert ghz_ideal_counts(2, 0) == {'00': 0, '11': 0}"],
  'reference_code': 'def ghz_ideal_counts(n, shots):\n'
                    '    ones = shots // 2\n'
                    "    return {'0' * n: shots - ones, '1' * n: ones}\n",
  'wrong_code': "def ghz_ideal_counts(n, shots):\n    half = shots // 2\n    return {'0' * n: half, '1' * n: half}\n",
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': 'run_tutorial_3_repetition_code_threshold (ideal count histograms)'},
  'oracle': {'kind': 'distribution', 'note': 'Qiskit Statevector(GHZ).probabilities_dict() = 1/2 on each key'}},
 {'task_id': 'jq_probabilities_little_endian',
  'domain': 'quantum',
  'entry_point': 'probabilities',
  'prompt': 'Write `probabilities(amps)` where `amps` is a statevector of 2**n complex amplitudes in little-endian '
            'order (index = sum of b_q * 2**q). Return a dict mapping each bitstring with probability above 1e-12 to '
            'its probability rounded to 12 decimals; bitstrings are written Qiskit-style with qubit 0 as the '
            'rightmost character. Use only the Python standard library.',
  'visible_assert': "assert (lambda r: {k for k, v in r.items() if abs(v) > 1e-9} == {'11', '00'} and all(abs(r[k] - "
                    "v) < 1e-6 for k, v in {'00': 0.5, '11': 0.5}.items()))(probabilities([0.7071067811865476, 0, 0, "
                    '0.7071067811865476]))',
  'hidden_asserts': ["assert (lambda r: {k for k, v in r.items() if abs(v) > 1e-9} == {'11', '00'} and all(abs(r[k] "
                     "- v) < 1e-6 for k, v in {'00': 0.5, '11': 0.5}.items()))(probabilities([0.7071067811865476, 0, "
                     '0, 0.7071067811865476]))',
                     "assert (lambda r: {k for k, v in r.items() if abs(v) > 1e-9} == {'01'} and all(abs(r[k] - v) < "
                     "1e-6 for k, v in {'01': 1.0}.items()))(probabilities([0, 1, 0, 0]))",
                     "assert (lambda r: {k for k, v in r.items() if abs(v) > 1e-9} == {'0'} and all(abs(r[k] - v) < "
                     "1e-6 for k, v in {'0': 1.0}.items()))(probabilities([1, 0]))",
                     "assert (lambda r: {k for k, v in r.items() if abs(v) > 1e-9} == {'0', '1'} and all(abs(r[k] - "
                     "v) < 1e-6 for k, v in {'0': 0.36, '1': 0.64}.items()))(probabilities([0.6, 0.8j]))",
                     "assert (lambda r: {k for k, v in r.items() if abs(v) > 1e-9} == {'110'} and all(abs(r[k] - v) "
                     "< 1e-6 for k, v in {'110': 1.0}.items()))(probabilities([0, 0, 0, 0, 0, 0, 1, 0]))",
                     "assert (lambda r: {k for k, v in r.items() if abs(v) > 1e-9} == {'11', '01', '00', '10'} and "
                     "all(abs(r[k] - v) < 1e-6 for k, v in {'00': 0.25, '01': 0.25, '10': 0.25, '11': "
                     '0.25}.items()))(probabilities([0.5, 0.5, 0.5j, -0.5]))',
                     "assert (lambda r: {k for k, v in r.items() if abs(v) > 1e-9} == {'001', '111'} and "
                     "all(abs(r[k] - v) < 1e-6 for k, v in {'001': 0.36, '111': 0.64}.items()))(probabilities([0, "
                     '0.6, 0, 0, 0, 0, 0, 0.8]))'],
  'reference_code': 'def probabilities(amps):\n'
                    '    n = max(1, (len(amps) - 1).bit_length())\n'
                    '    out = {}\n'
                    '    for i, a in enumerate(amps):\n'
                    '        p = abs(complex(a)) ** 2\n'
                    '        if p > 1e-12:\n'
                    "            out[format(i, '0%db' % n)] = round(p, 12)\n"
                    '    return out\n',
  'wrong_code': 'def probabilities(amps):\n'
                '    n = max(1, (len(amps) - 1).bit_length())\n'
                '    out = {}\n'
                '    for i, a in enumerate(amps):\n'
                '        p = abs(complex(a)) ** 2\n'
                '        if p > 1e-12:\n'
                "            out[format(i, '0%db' % n)[::-1]] = round(p, 12)\n"
                '    return out\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': '_decode_repetition_counts_pymatching (Qiskit bitstring order)'},
  'oracle': {'kind': 'distribution', 'note': 'Qiskit Statevector.probabilities_dict()'}},
 {'task_id': 'jq_marginal_one',
  'domain': 'quantum',
  'entry_point': 'marginal_one',
  'prompt': 'Write `marginal_one(amps, q)` returning the probability that qubit `q` is measured as 1, for a '
            'statevector `amps` of 2**n amplitudes in little-endian order (index = sum of b_k * 2**k, qubit 0 is the '
            'least significant bit). Use only the Python standard library.',
  'visible_assert': 'assert abs(marginal_one([0.7071067811865476, 0, 0, 0.7071067811865476], 0) - '
                    '(0.5000000000000001)) < 1e-6',
  'hidden_asserts': ['assert abs(marginal_one([0.7071067811865476, 0, 0, 0.7071067811865476], 0) - '
                     '(0.5000000000000001)) < 1e-6',
                     'assert abs(marginal_one([0, 1, 0, 0], 0) - (1.0)) < 1e-6',
                     'assert abs(marginal_one([0, 1, 0, 0], 1) - (0.0)) < 1e-6',
                     'assert abs(marginal_one([0.6, 0, 0.8, 0], 1) - (0.6400000000000001)) < 1e-6',
                     'assert abs(marginal_one([0, 0, 0, 0, 0.6, 0.8, 0, 0], 2) - (1.0)) < 1e-6',
                     'assert abs(marginal_one([0, 0, 0, 0, 0.6, 0.8, 0, 0], 0) - (0.6400000000000001)) < 1e-6',
                     'assert abs(marginal_one([0.5, 0.5, 0.5, 0.5], 1) - (0.5)) < 1e-6'],
  'reference_code': 'def marginal_one(amps, q):\n'
                    '    return sum(abs(complex(a)) ** 2 for i, a in enumerate(amps) if (i >> q) & 1)\n',
  'wrong_code': 'def marginal_one(amps, q):\n'
                '    n = (len(amps) - 1).bit_length()\n'
                '    return sum(abs(complex(a)) ** 2 for i, a in enumerate(amps) if (i >> (n - 1 - q)) & 1)\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/four_domain_algorithms/run_four_domain_quantum_algorithms.py',
             'symbol': '_reduced_density_matrix (single-qubit marginals)'},
  'oracle': {'kind': 'distribution', 'note': 'Qiskit Statevector.probabilities([q])[1]'}},
 {'task_id': 'jq_expect_pauli_string',
  'domain': 'quantum',
  'entry_point': 'expect_pauli',
  'prompt': 'Write `expect_pauli(amps, pauli)` returning the real expectation value <psi|P|psi> of the Pauli string '
            '`pauli` (characters I, X, Y, Z) on the normalised statevector `amps`. Use Qiskit conventions: '
            'amplitudes are little-endian (index = sum of b_q * 2**q) and the rightmost character of `pauli` acts on '
            'qubit 0. Use only the Python standard library.',
  'visible_assert': "assert abs(expect_pauli([0.7071067811865476, 0, 0, 0.7071067811865476], 'ZZ') - "
                    '(1.0000000000000002)) < 1e-6',
  'hidden_asserts': ["assert abs(expect_pauli([0.7071067811865476, 0, 0, 0.7071067811865476], 'ZZ') - "
                     '(1.0000000000000002)) < 1e-6',
                     "assert abs(expect_pauli([0, 1, 0, 0], 'IZ') - (-1.0)) < 1e-6",
                     "assert abs(expect_pauli([0, 1, 0, 0], 'ZI') - (1.0)) < 1e-6",
                     "assert abs(expect_pauli([0.7071067811865476, 0, 0, 0.7071067811865476], 'XX') - "
                     '(1.0000000000000002)) < 1e-6',
                     "assert abs(expect_pauli([0.7071067811865476, 0, 0, 0.7071067811865476], 'YY') - "
                     '(-1.0000000000000002)) < 1e-6',
                     "assert abs(expect_pauli([0.7071067811865476, 0.7071067811865476, 0, 0], 'IX') - "
                     '(1.0000000000000002)) < 1e-6',
                     "assert abs(expect_pauli([0.7071067811865476, 0.7071067811865476, 0, 0], 'XI') - (0.0)) < 1e-6",
                     "assert abs(expect_pauli([0.6, 0.8j], 'Y') - (0.96)) < 1e-6",
                     "assert abs(expect_pauli([0.5, 0.5j, 0.5, 0.5j], 'YI') - (0.0)) < 1e-6"],
  'reference_code': 'def expect_pauli(amps, pauli):\n'
                    '    n = len(pauli)\n'
                    '    out = [0j] * len(amps)\n'
                    '    for i, a in enumerate(amps):\n'
                    '        j, ph = i, 1 + 0j\n'
                    '        for q in range(n):\n'
                    '            c = pauli[n - 1 - q]\n'
                    '            b = (i >> q) & 1\n'
                    "            if c in 'XY':\n"
                    '                j ^= 1 << q\n'
                    "            if c == 'Z' and b:\n"
                    '                ph = -ph\n'
                    "            if c == 'Y':\n"
                    '                ph *= 1j if b == 0 else -1j\n'
                    '        out[j] += ph * complex(a)\n'
                    '    return sum(complex(x).conjugate() * y for x, y in zip(amps, out)).real\n',
  'wrong_code': 'def expect_pauli(amps, pauli):\n'
                '    n = len(pauli)\n'
                '    out = [0j] * len(amps)\n'
                '    for i, a in enumerate(amps):\n'
                '        j, ph = i, 1 + 0j\n'
                '        for q in range(n):\n'
                '            c = pauli[q]\n'
                '            b = (i >> q) & 1\n'
                "            if c in 'XY':\n"
                '                j ^= 1 << q\n'
                "            if c == 'Z' and b:\n"
                '                ph = -ph\n'
                "            if c == 'Y':\n"
                '                ph *= 1j if b == 0 else -1j\n'
                '        out[j] += ph * complex(a)\n'
                '    return sum(complex(x).conjugate() * y for x, y in zip(amps, out)).real\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/qiskit_floor_callback/floor_callback.py',
             'symbol': 'build_qiskit26_ising_hamiltonian (SparsePauliOp label order)'},
  'oracle': {'kind': 'statevector', 'note': 'Qiskit Statevector.expectation_value(Pauli(label))'}},
 {'task_id': 'jq_pure_state_fidelity',
  'domain': 'quantum',
  'entry_point': 'pure_fidelity',
  'prompt': 'Write `pure_fidelity(u, v)` returning the fidelity |<u|v>|**2 between two normalised pure states given '
            'as equal-length lists of complex amplitudes. Use only the Python standard library.',
  'visible_assert': 'assert abs(pure_fidelity([1, 0], [0, 1]) - (0.0)) < 1e-6',
  'hidden_asserts': ['assert abs(pure_fidelity([1, 0], [0, 1]) - (0.0)) < 1e-6',
                     'assert abs(pure_fidelity([1, 0], [1, 0]) - (1.0)) < 1e-6',
                     'assert abs(pure_fidelity([1, 0], [0.7071067811865476, 0.7071067811865476]) - '
                     '(0.5000000000000001)) < 1e-6',
                     'assert abs(pure_fidelity([0.7071067811865476, 0.7071067811865476], [0.7071067811865476, '
                     '0.7071067811865476j]) - (0.5000000000000002)) < 1e-6',
                     'assert abs(pure_fidelity([0.6, 0.8], [0.8, 0.6]) - (0.9216)) < 1e-6',
                     'assert abs(pure_fidelity([0.5, 0.5, 0.5, 0.5], [1, 0, 0, 0]) - (0.25)) < 1e-6',
                     'assert abs(pure_fidelity([0.6, 0.8j], [0.6, (-0-0.8j)]) - (0.07840000000000008)) < 1e-6'],
  'reference_code': 'def pure_fidelity(u, v):\n'
                    '    return abs(sum(complex(a).conjugate() * complex(b) for a, b in zip(u, v))) ** 2\n',
  'wrong_code': 'def pure_fidelity(u, v):\n'
                '    return abs(sum(complex(a).conjugate() * complex(b) for a, b in zip(u, v)))\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': 'run_tutorial_6_swap_test_benchmark (state overlap)'},
  'oracle': {'kind': 'statevector', 'note': 'QuTiP fidelity(ket, ket)**2'}},
 {'task_id': 'jq_pure_trace_distance',
  'domain': 'quantum',
  'entry_point': 'pure_trace_distance',
  'prompt': 'Write `pure_trace_distance(u, v)` returning the trace distance (1/2)||rho - sigma||_1 between the '
            'density matrices of two normalised pure states given as lists of complex amplitudes. Use only the '
            'Python standard library.',
  'visible_assert': 'assert abs(pure_trace_distance([1, 0], [1, 0]) - (0.0)) < 1e-6',
  'hidden_asserts': ['assert abs(pure_trace_distance([1, 0], [1, 0]) - (0.0)) < 1e-6',
                     'assert abs(pure_trace_distance([1, 0], [0, 1]) - (1.0)) < 1e-6',
                     'assert abs(pure_trace_distance([1, 0], [0.7071067811865476, 0.7071067811865476]) - '
                     '(0.7071067811865475)) < 1e-6',
                     'assert abs(pure_trace_distance([0.6, 0.8], [0.8, 0.6]) - (0.28)) < 1e-6',
                     'assert abs(pure_trace_distance([0.7071067811865476, 0.7071067811865476], [0.7071067811865476, '
                     '-0.7071067811865476j]) - (0.7071067811865474)) < 1e-6',
                     'assert abs(pure_trace_distance([1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]) - (0.8660254037844386)) < '
                     '1e-6'],
  'reference_code': 'import math\n'
                    '\n'
                    '\n'
                    'def pure_trace_distance(u, v):\n'
                    '    f = abs(sum(complex(a).conjugate() * complex(b) for a, b in zip(u, v))) ** 2\n'
                    '    return math.sqrt(max(0.0, 1.0 - f))\n',
  'wrong_code': 'import math\n'
                '\n'
                '\n'
                'def pure_trace_distance(u, v):\n'
                '    f = abs(sum(complex(a).conjugate() * complex(b) for a, b in zip(u, v))) ** 2\n'
                '    return max(0.0, 1.0 - f)\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': '_trace_distance'},
  'oracle': {'kind': 'statevector', 'note': 'QuTiP tracedist of the two ket2dm'}},
 {'task_id': 'jq_compose_single_qubit',
  'domain': 'quantum',
  'entry_point': 'compose_1q',
  'prompt': 'Write `compose_1q(gates)` returning the 2x2 unitary (a list of two rows, each a list of two complex '
            'numbers) of the circuit that applies the gates of `gates` in order, the first element acting first on '
            'the state. Gate names are "H", "X", "Y", "Z", "S", "SDG" (S-dagger) and "T", with their standard '
            'matrices. An empty list gives the identity. Use only the Python standard library.',
  'visible_assert': 'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                    'zip(x, y)) for x, y in zip(r, [[(0.7071067811865475+0j), (0.7071067811865475+0j)], '
                    "[(0.7071067811865475+0j), (-0.7071067811865475+0j)]])))(compose_1q(['H']))",
  'hidden_asserts': ['assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(0.7071067811865475+0j), (0.7071067811865475+0j)], '
                     "[(0.7071067811865475+0j), (-0.7071067811865475+0j)]])))(compose_1q(['H']))",
                     'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(1+0j), 0j], [0j, (1+0j)]])))(compose_1q([]))',
                     'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(0.7071067811865475+0j), (0.7071067811865475+0j)], '
                     "[0.7071067811865475j, -0.7071067811865475j]])))(compose_1q(['H', 'S']))",
                     'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(0.7071067811865475+0j), 0.7071067811865475j], '
                     "[(0.7071067811865475+0j), -0.7071067811865475j]])))(compose_1q(['S', 'H']))",
                     'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(0.7071067811865475+0j), (0.5+0.4999999999999999j)], '
                     "[-0.7071067811865475j, (-0.4999999999999999+0.5j)]])))(compose_1q(['T', 'H', 'SDG']))",
                     'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     "zip(x, y)) for x, y in zip(r, [[-1j, 0j], [0j, 1j]])))(compose_1q(['X', 'Y']))",
                     'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(0.8535533905932736+0.3535533905932737j), '
                     '(0.14644660940672616-0.3535533905932737j)], [(0.3535533905932737+0.14644660940672616j), '
                     "(-0.3535533905932737+0.8535533905932736j)]])))(compose_1q(['H', 'T', 'H', 'S']))"],
  'reference_code': 'import cmath\n'
                    'import math\n'
                    '\n'
                    '\n'
                    'def compose_1q(gates):\n'
                    '    s = 1 / math.sqrt(2)\n'
                    '    m = {"H": ((s, s), (s, -s)), "X": ((0, 1), (1, 0)), "Y": ((0, -1j), (1j, 0)), "Z": ((1, 0), '
                    '(0, -1)),\n'
                    '         "S": ((1, 0), (0, 1j)), "SDG": ((1, 0), (0, -1j)), "T": ((1, 0), (0, cmath.exp(1j * '
                    'math.pi / 4)))}\n'
                    '    u = [[1 + 0j, 0j], [0j, 1 + 0j]]\n'
                    '    for g in gates:\n'
                    '        a = m[g]\n'
                    '        u = [[sum(a[i][k] * u[k][j] for k in range(2)) for j in range(2)] for i in range(2)]\n'
                    '    return [[complex(x) for x in row] for row in u]\n',
  'wrong_code': 'import cmath\n'
                'import math\n'
                '\n'
                '\n'
                'def compose_1q(gates):\n'
                '    s = 1 / math.sqrt(2)\n'
                '    m = {"H": ((s, s), (s, -s)), "X": ((0, 1), (1, 0)), "Y": ((0, -1j), (1j, 0)), "Z": ((1, 0), (0, '
                '-1)),\n'
                '         "S": ((1, 0), (0, 1j)), "SDG": ((1, 0), (0, -1j)), "T": ((1, 0), (0, cmath.exp(1j * '
                'math.pi / 4)))}\n'
                '    u = [[1 + 0j, 0j], [0j, 1 + 0j]]\n'
                '    for g in gates:\n'
                '        a = m[g]\n'
                '        u = [[sum(u[i][k] * a[k][j] for k in range(2)) for j in range(2)] for i in range(2)]\n'
                '    return [[complex(x) for x in row] for row in u]\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': 'run_tutorial_2_rz_oscillations (gate-sequence unitaries)'},
  'oracle': {'kind': 'unitary', 'note': 'Qiskit Operator(QuantumCircuit) of the same gate list'}},
 {'task_id': 'jq_crx_matrix',
  'domain': 'quantum',
  'entry_point': 'crx_matrix',
  'prompt': 'Write `crx_matrix(theta)` returning the 4x4 unitary (list of rows of complex numbers) of a '
            'controlled-RX(theta) gate with control qubit 0 and target qubit 1, in the little-endian (Qiskit) basis '
            'order |q1 q0> = |00>, |01>, |10>, |11> (index = q0 + 2*q1). RX(theta) = [[cos(theta/2), -i '
            'sin(theta/2)], [-i sin(theta/2), cos(theta/2)]]. Use only the Python standard library.',
  'visible_assert': 'assert (lambda r: len(r) == 4 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                    'zip(x, y)) for x, y in zip(r, [[(1+0j), 0j, 0j, 0j], [0j, (1+0j), 0j, -0j], [0j, 0j, (1+0j), '
                    '0j], [0j, -0j, 0j, (1+0j)]])))(crx_matrix(0.0))',
  'hidden_asserts': ['assert (lambda r: len(r) == 4 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(1+0j), 0j, 0j, 0j], [0j, (1+0j), 0j, -0j], [0j, 0j, (1+0j), '
                     '0j], [0j, -0j, 0j, (1+0j)]])))(crx_matrix(0.0))',
                     'assert (lambda r: len(r) == 4 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(1+0j), 0j, 0j, 0j], [0j, (6.123233995736766e-17+0j), 0j, '
                     '-1j], [0j, 0j, (1+0j), 0j], [0j, -1j, 0j, '
                     '(6.123233995736766e-17+0j)]])))(crx_matrix(3.141592653589793))',
                     'assert (lambda r: len(r) == 4 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(1+0j), 0j, 0j, 0j], [0j, (0.7071067811865476+0j), 0j, '
                     '-0.7071067811865475j], [0j, 0j, (1+0j), 0j], [0j, -0.7071067811865475j, 0j, '
                     '(0.7071067811865476+0j)]])))(crx_matrix(1.5707963267948966))',
                     'assert (lambda r: len(r) == 4 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(1+0j), 0j, 0j, 0j], [0j, (0.9393727128473789+0j), 0j, '
                     '-0.34289780745545134j], [0j, 0j, (1+0j), 0j], [0j, -0.34289780745545134j, 0j, '
                     '(0.9393727128473789+0j)]])))(crx_matrix(0.7))',
                     'assert (lambda r: len(r) == 4 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(1+0j), 0j, 0j, 0j], [0j, (0.5403023058681398+0j), 0j, '
                     '0.8414709848078965j], [0j, 0j, (1+0j), 0j], [0j, 0.8414709848078965j, 0j, '
                     '(0.5403023058681398+0j)]])))(crx_matrix(-2.0))',
                     'assert (lambda r: len(r) == 4 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(1+0j), 0j, 0j, 0j], [0j, (-1+0j), 0j, '
                     '-1.2246467991473532e-16j], [0j, 0j, (1+0j), 0j], [0j, -1.2246467991473532e-16j, 0j, '
                     '(-1+0j)]])))(crx_matrix(6.283185307179586))'],
  'reference_code': 'import math\n'
                    '\n'
                    '\n'
                    'def crx_matrix(theta):\n'
                    '    c, s = math.cos(theta / 2), math.sin(theta / 2)\n'
                    '    m = [[0j] * 4 for _ in range(4)]\n'
                    '    m[0][0] = m[2][2] = 1 + 0j\n'
                    '    m[1][1] = m[3][3] = complex(c)\n'
                    '    m[1][3] = m[3][1] = complex(0, -s)\n'
                    '    return m\n',
  'wrong_code': 'import math\n'
                '\n'
                '\n'
                'def crx_matrix(theta):\n'
                '    c, s = math.cos(theta / 2), math.sin(theta / 2)\n'
                '    m = [[0j] * 4 for _ in range(4)]\n'
                '    m[0][0] = m[1][1] = 1 + 0j\n'
                '    m[2][2] = m[3][3] = complex(c)\n'
                '    m[2][3] = m[3][2] = complex(0, -s)\n'
                '    return m\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': '_build_official_5clause_3sat_phase_oracle (controlled rotations, Qiskit order)'},
  'oracle': {'kind': 'unitary', 'note': 'Qiskit Operator of qc.crx(theta, 0, 1)'}},
 {'task_id': 'jq_pauli_product_phase',
  'domain': 'quantum',
  'entry_point': 'pauli_product',
  'prompt': 'Write `pauli_product(p, q)` for two Pauli strings of equal length (characters I, X, Y, Z, one per '
            'qubit). Return the matrix product p*q (p on the left, site by site) as a tuple `(phase, string)` where '
            'phase is one of the complex numbers 1, 1j, -1, -1j and string is the resulting Pauli string. Use only '
            'the Python standard library.',
  'visible_assert': "assert pauli_product('XX', 'XX') == ((1+0j), 'II')",
  'hidden_asserts': ["assert pauli_product('XX', 'XX') == ((1+0j), 'II')",
                     "assert pauli_product('X', 'Y') == (1j, 'Z')",
                     "assert pauli_product('Y', 'X') == (-1j, 'Z')",
                     "assert pauli_product('XZ', 'ZX') == ((1+0j), 'YY')",
                     "assert pauli_product('XYZ', 'YZX') == ((-0-1j), 'ZXY')",
                     "assert pauli_product('IZI', 'XXX') == (1j, 'XYX')",
                     "assert pauli_product('ZZ', 'YY') == ((-1+0j), 'XX')",
                     "assert pauli_product('YIZ', 'ZYI') == (1j, 'XYZ')"],
  'reference_code': 'def pauli_product(p, q):\n'
                    "    table = {('X', 'Y'): (1j, 'Z'), ('Y', 'Z'): (1j, 'X'), ('Z', 'X'): (1j, 'Y'),\n"
                    "             ('Y', 'X'): (-1j, 'Z'), ('Z', 'Y'): (-1j, 'X'), ('X', 'Z'): (-1j, 'Y')}\n"
                    '    phase, out = 1 + 0j, []\n'
                    '    for a, b in zip(p, q):\n'
                    "        if a == 'I':\n"
                    '            out.append(b)\n'
                    "        elif b == 'I':\n"
                    '            out.append(a)\n'
                    '        elif a == b:\n'
                    "            out.append('I')\n"
                    '        else:\n'
                    '            ph, c = table[(a, b)]\n'
                    '            phase *= ph\n'
                    '            out.append(c)\n'
                    "    return (phase, ''.join(out))\n",
  'wrong_code': 'def pauli_product(p, q):\n'
                "    table = {('X', 'Y'): (-1j, 'Z'), ('Y', 'Z'): (-1j, 'X'), ('Z', 'X'): (-1j, 'Y'),\n"
                "             ('Y', 'X'): (1j, 'Z'), ('Z', 'Y'): (1j, 'X'), ('X', 'Z'): (1j, 'Y')}\n"
                '    phase, out = 1 + 0j, []\n'
                '    for a, b in zip(p, q):\n'
                "        if a == 'I':\n"
                '            out.append(b)\n'
                "        elif b == 'I':\n"
                '            out.append(a)\n'
                '        elif a == b:\n'
                "            out.append('I')\n"
                '        else:\n'
                '            ph, c = table[(a, b)]\n'
                '            phase *= ph\n'
                '            out.append(c)\n'
                "    return (phase, ''.join(out))\n",
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/four_domain_algorithms/run_four_domain_quantum_algorithms.py',
             'symbol': 'build_jw_majorana_8 (Pauli products of Jordan-Wigner strings)'},
  'oracle': {'kind': 'stim_tableau', 'note': 'stim.PauliString(p) * stim.PauliString(q)'}},
 {'task_id': 'jq_paulis_commute',
  'domain': 'quantum',
  'entry_point': 'paulis_commute',
  'prompt': 'Write `paulis_commute(p, q)` returning True if the two Pauli strings (equal length, characters I, X, Y, '
            'Z) commute as operators and False if they anticommute. Use only the Python standard library.',
  'visible_assert': "assert paulis_commute('XX', 'ZZ') == True",
  'hidden_asserts': ["assert paulis_commute('XX', 'ZZ') == True",
                     "assert paulis_commute('XI', 'XZ') == True",
                     "assert paulis_commute('X', 'Z') == False",
                     "assert paulis_commute('XYZ', 'ZYX') == True",
                     "assert paulis_commute('XZZXI', 'IXZZX') == True",
                     "assert paulis_commute('YY', 'ZI') == False",
                     "assert paulis_commute('IIII', 'XYZY') == True",
                     "assert paulis_commute('ZX', 'XZ') == True"],
  'reference_code': 'def paulis_commute(p, q):\n'
                    "    n = sum(1 for a, b in zip(p, q) if a != 'I' and b != 'I' and a != b)\n"
                    '    return n % 2 == 0\n',
  'wrong_code': 'def paulis_commute(p, q):\n'
                "    n = sum(1 for a, b in zip(p, q) if a != 'I' and b != 'I')\n"
                '    return n % 2 == 0\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/four_domain_algorithms/run_four_domain_quantum_algorithms.py',
             'symbol': 'build_jw_majorana_8 (anticommutation relations)'},
  'oracle': {'kind': 'stim_tableau', 'note': 'stim.PauliString(p).commutes(stim.PauliString(q))'}},
 {'task_id': 'jq_pauli_symplectic',
  'domain': 'quantum',
  'entry_point': 'pauli_to_symplectic',
  'prompt': 'Write `pauli_to_symplectic(p)` mapping a Pauli string (characters I, X, Y, Z) to its binary symplectic '
            'form: a tuple `(xs, zs)` of two lists of 0/1 integers, where X has x=1, z=0; Z has x=0, z=1; Y has x=1, '
            'z=1; I has x=0, z=0. Use only the Python standard library.',
  'visible_assert': "assert pauli_to_symplectic('XZ') == ([1, 0], [0, 1])",
  'hidden_asserts': ["assert pauli_to_symplectic('XZ') == ([1, 0], [0, 1])",
                     "assert pauli_to_symplectic('Y') == ([1], [1])",
                     "assert pauli_to_symplectic('IIII') == ([0, 0, 0, 0], [0, 0, 0, 0])",
                     "assert pauli_to_symplectic('XYZI') == ([1, 1, 0, 0], [0, 1, 1, 0])",
                     "assert pauli_to_symplectic('YYY') == ([1, 1, 1], [1, 1, 1])",
                     "assert pauli_to_symplectic('ZIXY') == ([0, 0, 1, 1], [1, 0, 0, 1])"],
  'reference_code': 'def pauli_to_symplectic(p):\n'
                    "    xs = [1 if c in 'XY' else 0 for c in p]\n"
                    "    zs = [1 if c in 'ZY' else 0 for c in p]\n"
                    '    return (xs, zs)\n',
  'wrong_code': 'def pauli_to_symplectic(p):\n'
                "    xs = [1 if c in 'XY' else 0 for c in p]\n"
                "    zs = [1 if c == 'Z' else 0 for c in p]\n"
                '    return (xs, zs)\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_hackathon_devoxx_anb_examples.py',
             'symbol': 'stabilizer bookkeeping in the hackathon examples'},
  'oracle': {'kind': 'stim_tableau', 'note': 'stim.PauliString(p).to_numpy()'}},
 {'task_id': 'jq_cnot_conjugation',
  'domain': 'quantum',
  'entry_point': 'conjugate_by_cnot',
  'prompt': 'Write `conjugate_by_cnot(pauli, control, target)` returning the Pauli string C P C^dagger, where C is a '
            'CNOT gate and character k of the Pauli string `pauli` (I, X, Y, Z) acts on qubit k. Return a tuple '
            '`(sign, string)` with sign +1 or -1. Use only the Python standard library.',
  'visible_assert': "assert conjugate_by_cnot('II', 0, 1) == (1, 'II')",
  'hidden_asserts': ["assert conjugate_by_cnot('II', 0, 1) == (1, 'II')",
                     "assert conjugate_by_cnot('XI', 0, 1) == (1, 'XX')",
                     "assert conjugate_by_cnot('IZ', 0, 1) == (1, 'ZZ')",
                     "assert conjugate_by_cnot('ZZ', 0, 1) == (1, 'IZ')",
                     "assert conjugate_by_cnot('YY', 0, 1) == (-1, 'XZ')",
                     "assert conjugate_by_cnot('XY', 0, 1) == (1, 'YZ')",
                     "assert conjugate_by_cnot('IZX', 2, 0) == (1, 'XZX')",
                     "assert conjugate_by_cnot('YIZ', 0, 2) == (1, 'XIY')"],
  'reference_code': 'def conjugate_by_cnot(pauli, control, target):\n'
                    "    xs = [c in 'XY' for c in pauli]\n"
                    "    zs = [c in 'ZY' for c in pauli]\n"
                    '    xc, zc, xt, zt = xs[control], zs[control], xs[target], zs[target]\n'
                    '    sign = -1 if (xc and zt and (xt == zc)) else 1\n'
                    '    xs[target] = xt != xc\n'
                    '    zs[control] = zc != zt\n'
                    "    out = ''.join('IXZY'[x + 2 * z] for x, z in zip(xs, zs))\n"
                    '    return (sign, out)\n',
  'wrong_code': 'def conjugate_by_cnot(pauli, control, target):\n'
                "    xs = [c in 'XY' for c in pauli]\n"
                "    zs = [c in 'ZY' for c in pauli]\n"
                '    xc, zc, xt, zt = xs[control], zs[control], xs[target], zs[target]\n'
                '    sign = -1 if (xt and zc and (xc == zt)) else 1\n'
                '    xs[control] = xc != xt\n'
                '    zs[target] = zt != zc\n'
                "    out = ''.join('IXZY'[x + 2 * z] for x, z in zip(xs, zs))\n"
                '    return (sign, out)\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_hackathon_devoxx_anb_examples.py',
             'symbol': 'Clifford propagation of Pauli errors'},
  'oracle': {'kind': 'stim_tableau', 'note': "stim.Circuit('CNOT c t').to_tableau()(stim.PauliString(p))"}},
 {'task_id': 'jq_hadamard_conjugation',
  'domain': 'quantum',
  'entry_point': 'conjugate_by_h',
  'prompt': 'Write `conjugate_by_h(pauli, q)` returning H P H^dagger for a Hadamard on qubit q, where character k of '
            '`pauli` (I, X, Y, Z) acts on qubit k. Return `(sign, string)` with sign +1 or -1. Use only the Python '
            'standard library.',
  'visible_assert': "assert conjugate_by_h('XI', 0) == (1, 'ZI')",
  'hidden_asserts': ["assert conjugate_by_h('XI', 0) == (1, 'ZI')",
                     "assert conjugate_by_h('ZZ', 1) == (1, 'ZX')",
                     "assert conjugate_by_h('Y', 0) == (-1, 'Y')",
                     "assert conjugate_by_h('IYX', 1) == (-1, 'IYX')",
                     "assert conjugate_by_h('IYX', 2) == (1, 'IYZ')",
                     "assert conjugate_by_h('III', 1) == (1, 'III')",
                     "assert conjugate_by_h('YZ', 0) == (-1, 'YZ')"],
  'reference_code': 'def conjugate_by_h(pauli, q):\n'
                    '    c = pauli[q]\n'
                    '    sign, new = 1, c\n'
                    "    if c == 'X':\n"
                    "        new = 'Z'\n"
                    "    elif c == 'Z':\n"
                    "        new = 'X'\n"
                    "    elif c == 'Y':\n"
                    '        sign = -1\n'
                    '    return (sign, pauli[:q] + new + pauli[q + 1:])\n',
  'wrong_code': 'def conjugate_by_h(pauli, q):\n'
                '    c = pauli[q]\n'
                '    sign, new = 1, c\n'
                "    if c == 'X':\n"
                "        new = 'Z'\n"
                "    elif c == 'Z':\n"
                "        new = 'X'\n"
                "    elif c == 'Y':\n"
                '        sign = 1\n'
                '    return (sign, pauli[:q] + new + pauli[q + 1:])\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_hackathon_devoxx_anb_examples.py',
             'symbol': 'Clifford propagation of Pauli errors'},
  'oracle': {'kind': 'stim_tableau', 'note': "stim.Circuit('H q').to_tableau()(stim.PauliString(p))"}},
 {'task_id': 'jq_phase_gate_conjugation',
  'domain': 'quantum',
  'entry_point': 'conjugate_by_s',
  'prompt': 'Write `conjugate_by_s(pauli, q)` returning S P S^dagger for the phase gate S = diag(1, i) on qubit q, '
            'where character k of `pauli` (I, X, Y, Z) acts on qubit k. Return `(sign, string)` with sign +1 or -1. '
            'Use only the Python standard library.',
  'visible_assert': "assert conjugate_by_s('Z', 0) == (1, 'Z')",
  'hidden_asserts': ["assert conjugate_by_s('Z', 0) == (1, 'Z')",
                     "assert conjugate_by_s('X', 0) == (1, 'Y')",
                     "assert conjugate_by_s('Y', 0) == (-1, 'X')",
                     "assert conjugate_by_s('IX', 1) == (1, 'IY')",
                     "assert conjugate_by_s('YZ', 0) == (-1, 'XZ')",
                     "assert conjugate_by_s('ZY', 1) == (-1, 'ZX')",
                     "assert conjugate_by_s('III', 2) == (1, 'III')"],
  'reference_code': 'def conjugate_by_s(pauli, q):\n'
                    '    c = pauli[q]\n'
                    '    sign, new = 1, c\n'
                    "    if c == 'X':\n"
                    "        new = 'Y'\n"
                    "    elif c == 'Y':\n"
                    "        new, sign = 'X', -1\n"
                    '    return (sign, pauli[:q] + new + pauli[q + 1:])\n',
  'wrong_code': 'def conjugate_by_s(pauli, q):\n'
                '    c = pauli[q]\n'
                '    sign, new = 1, c\n'
                "    if c == 'X':\n"
                "        new, sign = 'Y', -1\n"
                "    elif c == 'Y':\n"
                "        new = 'X'\n"
                '    return (sign, pauli[:q] + new + pauli[q + 1:])\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_hackathon_devoxx_anb_examples.py',
             'symbol': 'Clifford propagation of Pauli errors'},
  'oracle': {'kind': 'stim_tableau', 'note': "stim.Circuit('S q').to_tableau()(stim.PauliString(p))"}},
 {'task_id': 'jq_repetition_syndrome',
  'domain': 'quantum',
  'entry_point': 'repetition_syndrome',
  'prompt': 'Write `repetition_syndrome(bits)` for a bit-flip repetition code whose data qubits hold the classical '
            'bits `bits` (list of 0/1, length n >= 2). Return the list of the n-1 parity checks, check i being '
            'bits[i] XOR bits[i+1]. Use only the Python standard library.',
  'visible_assert': 'assert repetition_syndrome([0, 0, 0]) == [0, 0]',
  'hidden_asserts': ['assert repetition_syndrome([0, 0, 0]) == [0, 0]',
                     'assert repetition_syndrome([1, 0, 0]) == [1, 0]',
                     'assert repetition_syndrome([0, 1, 0]) == [1, 1]',
                     'assert repetition_syndrome([0, 0, 1, 1, 0]) == [0, 1, 0, 1]',
                     'assert repetition_syndrome([1, 1]) == [0]',
                     'assert repetition_syndrome([1, 0, 1, 0, 1]) == [1, 1, 1, 1]',
                     'assert repetition_syndrome([1, 1, 1, 0]) == [0, 0, 1]'],
  'reference_code': 'def repetition_syndrome(bits):\n'
                    '    return [bits[i] ^ bits[i + 1] for i in range(len(bits) - 1)]\n',
  'wrong_code': 'def repetition_syndrome(bits):\n    return [bits[0] ^ bits[i + 1] for i in range(len(bits) - 1)]\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': '_build_rep_qec_circuit'},
  'oracle': {'kind': 'stim_tableau',
             'note': 'Stim circuit: X on data qubits, CNOT parity extraction to ancillas, M ancillas'}},
 {'task_id': 'jq_majority_logical_error',
  'domain': 'quantum',
  'entry_point': 'majority_logical_error',
  'prompt': 'Write `majority_logical_error(d, p)` returning the exact probability that majority-vote decoding of a '
            'distance-d repetition code (d odd) fails when each of the d bits flips independently with probability '
            'p, i.e. when at least (d+1)/2 bits flip. Use only the Python standard library.',
  'visible_assert': 'assert abs(majority_logical_error(3, 1.0) - (1.0)) < 1e-6',
  'hidden_asserts': ['assert abs(majority_logical_error(3, 1.0) - (1.0)) < 1e-6',
                     'assert abs(majority_logical_error(1, 0.2) - (0.2)) < 1e-6',
                     'assert abs(majority_logical_error(3, 0.1) - (0.028000000000000008)) < 1e-6',
                     'assert abs(majority_logical_error(5, 0.05) - (0.0011581250000000003)) < 1e-6',
                     'assert abs(majority_logical_error(7, 0.3) - (0.12603599999999995)) < 1e-6',
                     'assert abs(majority_logical_error(3, 0.0) - (0.0)) < 1e-6',
                     'assert abs(majority_logical_error(9, 0.5) - (0.5)) < 1e-6'],
  'reference_code': 'import math\n'
                    '\n'
                    '\n'
                    'def majority_logical_error(d, p):\n'
                    '    return sum(math.comb(d, k) * p ** k * (1 - p) ** (d - k) for k in range((d + 1) // 2, d + '
                    '1))\n',
  'wrong_code': 'import math\n'
                '\n'
                '\n'
                'def majority_logical_error(d, p):\n'
                '    return sum(math.comb(d, k) * p ** k * (1 - p) ** (d - k) for k in range(d // 2, d + 1))\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/error_benchmark/bench_error_sims.py',
             'symbol': 'exact_tail'},
  'oracle': {'kind': 'distribution',
             'note': 'repo bench_error_sims.exact_tail values and a Stim X_ERROR sampling check (5 sigma)'}},
 {'task_id': 'jq_cat_bitflip_probability',
  'domain': 'quantum',
  'entry_point': 'cat_bitflip_prob',
  'prompt': 'Write `cat_bitflip_prob(alpha_sq, px_sat=0.0)` returning the bit-flip probability of a dissipative cat '
            'qubit with mean photon number alpha_sq: 0.5*exp(-2*alpha_sq) + px_sat, capped at 0.5. Use only the '
            'Python standard library.',
  'visible_assert': 'assert abs(cat_bitflip_prob(0.1, 0.5) - (0.5)) < 1e-6',
  'hidden_asserts': ['assert abs(cat_bitflip_prob(0.1, 0.5) - (0.5)) < 1e-6',
                     'assert abs(cat_bitflip_prob(1.0) - (0.06766764161830635)) < 1e-6',
                     'assert abs(cat_bitflip_prob(4.0) - (0.00016773131395125593)) < 1e-6',
                     'assert abs(cat_bitflip_prob(2.5, 0.001) - (0.0043689734995427335)) < 1e-6',
                     'assert abs(cat_bitflip_prob(0.0) - (0.5)) < 1e-6',
                     'assert abs(cat_bitflip_prob(8.0, 1e-09) - (5.726758735962956e-08)) < 1e-6'],
  'reference_code': 'import math\n'
                    '\n'
                    '\n'
                    'def cat_bitflip_prob(alpha_sq, px_sat=0.0):\n'
                    '    return min(0.5 * math.exp(-2.0 * alpha_sq) + px_sat, 0.5)\n',
  'wrong_code': 'import math\n'
                '\n'
                '\n'
                'def cat_bitflip_prob(alpha_sq, px_sat=0.0):\n'
                '    return min(0.5 * math.exp(-alpha_sq) + px_sat, 0.5)\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/cat_noise_models/cat_noise_models.py',
             'symbol': 'cx_bitflip_prob'},
  'oracle': {'kind': 'repo_test', 'note': "values equal the repo's cat_noise_models.cx_bitflip_prob"}},
 {'task_id': 'jq_rotated_surface_counts',
  'domain': 'quantum',
  'entry_point': 'rotated_surface_counts',
  'prompt': 'Write `rotated_surface_counts(d)` returning a tuple `(data, x_checks, z_checks)` with the number of '
            'data qubits, X-type stabilisers and Z-type stabilisers of a distance-d rotated surface code patch (d '
            'odd, d >= 1). Use only the Python standard library.',
  'visible_assert': 'assert rotated_surface_counts(1) == (1, 0, 0)',
  'hidden_asserts': ['assert rotated_surface_counts(1) == (1, 0, 0)',
                     'assert rotated_surface_counts(3) == (9, 4, 4)',
                     'assert rotated_surface_counts(5) == (25, 12, 12)',
                     'assert rotated_surface_counts(7) == (49, 24, 24)',
                     'assert rotated_surface_counts(11) == (121, 60, 60)',
                     'assert rotated_surface_counts(25) == (625, 312, 312)'],
  'reference_code': 'def rotated_surface_counts(d):\n    k = (d * d - 1) // 2\n    return (d * d, k, k)\n',
  'wrong_code': 'def rotated_surface_counts(d):\n    return (d * d + (d - 1) ** 2, d * (d - 1), d * (d - 1))\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/kickmix_kaggle_benchmarks/kickmix_e2e_benchmarks.py',
             'symbol': 'evaluate_unfolded_and_cat_factory_codesign (surface-code patch accounting)'},
  'oracle': {'kind': 'stim_tableau',
             'note': "stim.Circuit.generated('surface_code:rotated_memory_z', distance=d).num_qubits == 2*d*d - 1"}},
 {'task_id': 'jq_repetition_memory_detectors',
  'domain': 'quantum',
  'entry_point': 'repetition_memory_detectors',
  'prompt': 'Write `repetition_memory_detectors(d, rounds)` returning the number of detectors of a distance-d '
            'repetition-code memory experiment: each of `rounds` rounds measures the d-1 neighbouring parity checks '
            'and every check outcome is compared with the previous round (the first round with 0), and a final round '
            'of d-1 detectors is built from the data-qubit measurements. Use only the Python standard library.',
  'visible_assert': 'assert repetition_memory_detectors(1, 5) == 0',
  'hidden_asserts': ['assert repetition_memory_detectors(1, 5) == 0',
                     'assert repetition_memory_detectors(3, 1) == 4',
                     'assert repetition_memory_detectors(3, 4) == 10',
                     'assert repetition_memory_detectors(5, 10) == 44',
                     'assert repetition_memory_detectors(7, 2) == 18',
                     'assert repetition_memory_detectors(2, 3) == 4'],
  'reference_code': 'def repetition_memory_detectors(d, rounds):\n    return (d - 1) * (rounds + 1)\n',
  'wrong_code': 'def repetition_memory_detectors(d, rounds):\n    return (d - 1) * rounds\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': 'run_tutorial_3_repetition_code_threshold'},
  'oracle': {'kind': 'stim_tableau',
             'note': "stim.Circuit.generated('repetition_code:memory', distance=d, rounds=rounds).num_detectors"}},
 {'task_id': 'jq_dephasing_channel',
  'domain': 'quantum',
  'entry_point': 'dephase',
  'prompt': 'Write `dephase(rho, p)` applying the phase-flip channel rho -> (1-p) rho + p Z rho Z to a 2x2 density '
            'matrix `rho` (list of two rows of complex numbers). Return the new 2x2 matrix as a list of rows of '
            'complex numbers. Use only the Python standard library.',
  'visible_assert': 'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                    'zip(x, y)) for x, y in zip(r, [[(1+0j), 0j], [0j, 0j]])))(dephase([[1, 0], [0, 0]], 0.3))',
  'hidden_asserts': ['assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(1+0j), 0j], [0j, 0j]])))(dephase([[1, 0], [0, 0]], 0.3))',
                     'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(0.5+0j), 0j], [0j, (0.5+0j)]])))(dephase([[0.5, 0.5], [0.5, '
                     '0.5]], 0.5))',
                     'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(0.5+0j), (0.4+0j)], [(0.4+0j), (0.5+0j)]])))(dephase([[0.5, '
                     '0.5], [0.5, 0.5]], 0.1))',
                     'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(0.5+0j), -0.25j], [0.25j, (0.5+0j)]])))(dephase([[0.5, '
                     '(-0-0.5j)], [0.5j, 0.5]], 0.25))',
                     'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(0.36+0j), (-0.48+0j)], [(-0.48+0j), '
                     '(0.64+0j)]])))(dephase([[0.36, 0.48], [0.48, 0.64]], 1.0))',
                     'assert (lambda r: len(r) == 2 and all(len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in '
                     'zip(x, y)) for x, y in zip(r, [[(0.7+0j), (0.2+0.1j)], [(0.2-0.1j), '
                     '(0.3+0j)]])))(dephase([[0.7, (0.2+0.1j)], [(0.2-0.1j), 0.3]], 0.0))'],
  'reference_code': 'def dephase(rho, p):\n'
                    '    f = 1 - 2 * p\n'
                    '    return [[complex(rho[0][0]), complex(rho[0][1]) * f], [complex(rho[1][0]) * f, '
                    'complex(rho[1][1])]]\n',
  'wrong_code': 'def dephase(rho, p):\n'
                '    f = 1 - p\n'
                '    return [[complex(rho[0][0]), complex(rho[0][1]) * f], [complex(rho[1][0]) * f, '
                'complex(rho[1][1])]]\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/error_benchmark/bench_w24_loop.py',
             'symbol': 'exact_shor_ler (independent X/Z flip channels)'},
  'oracle': {'kind': 'reference_values', 'note': 'QuTiP: (1-p)*rho + p*sigmaz()*rho*sigmaz()'}},
 {'task_id': 'jq_depolarized_bloch',
  'domain': 'quantum',
  'entry_point': 'depolarize_bloch',
  'prompt': 'Write `depolarize_bloch(r, p)` for the single-qubit depolarising channel rho -> (1-p) rho + p I/2. '
            'Given the input Bloch vector `r` = (x, y, z), return the output Bloch vector as a tuple of three '
            'floats. Use only the Python standard library.',
  'visible_assert': 'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.0, 0.0, '
                    '1.0])))(depolarize_bloch((0, 0, 1), 0.0))',
  'hidden_asserts': ['assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.0, 0.0, '
                     '1.0])))(depolarize_bloch((0, 0, 1), 0.0))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.0, 0.0, '
                     '0.7])))(depolarize_bloch((0, 0, 1), 0.3))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.0, 0.0, '
                     '0.0])))(depolarize_bloch((1, 0, 0), 1.0))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.3, 0.0, '
                     '0.4])))(depolarize_bloch((0.6, 0, 0.8), 0.5))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.0, -0.25, '
                     '0.0])))(depolarize_bloch((0, -1, 0), 0.75))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, [0.0, 0.0, '
                     '0.0])))(depolarize_bloch((0.0, 0.0, 0.0), 0.2))'],
  'reference_code': 'def depolarize_bloch(r, p):\n    return tuple((1 - p) * c for c in r)\n',
  'wrong_code': 'def depolarize_bloch(r, p):\n    return tuple((1 - 4 * p / 3) * c for c in r)\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/error_benchmark/bench_w24_loop.py',
             'symbol': 'worst_case_ler (noise channel bookkeeping)'},
  'oracle': {'kind': 'reference_values', 'note': 'QuTiP: Bloch vector of (1-p)*rho + p*I/2'}},
 {'task_id': 'jq_swap_test_p0',
  'domain': 'quantum',
  'entry_point': 'swap_test_p0',
  'prompt': 'Write `swap_test_p0(u, v)` returning the probability that the control qubit of a swap test reads 0 (H '
            'on control, controlled-SWAP of the two registers, H on control) for two normalised pure states u and v '
            'given as equal-length lists of complex amplitudes. Use only the Python standard library.',
  'visible_assert': 'assert abs(swap_test_p0([1, 0], [1, 0]) - (1.0)) < 1e-6',
  'hidden_asserts': ['assert abs(swap_test_p0([1, 0], [1, 0]) - (1.0)) < 1e-6',
                     'assert abs(swap_test_p0([1, 0], [0, 1]) - (0.5)) < 1e-6',
                     'assert abs(swap_test_p0([1, 0], [0.7071067811865476, 0.7071067811865476]) - (0.75)) < 1e-6',
                     'assert abs(swap_test_p0([0.6, 0.8], [0.8, 0.6]) - (0.9608)) < 1e-6',
                     'assert abs(swap_test_p0([0.7071067811865476, 0.7071067811865476], [0.7071067811865476, '
                     '-0.7071067811865476]) - (0.5)) < 1e-6',
                     'assert abs(swap_test_p0([1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]) - (0.625)) < 1e-6'],
  'reference_code': 'def swap_test_p0(u, v):\n'
                    '    ov = abs(sum(complex(a).conjugate() * complex(b) for a, b in zip(u, v))) ** 2\n'
                    '    return (1 + ov) / 2\n',
  'wrong_code': 'def swap_test_p0(u, v):\n'
                '    ov = abs(sum(complex(a).conjugate() * complex(b) for a, b in zip(u, v)))\n'
                '    return (1 + ov) / 2\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': '_build_swap_test_circuit / run_tutorial_6_swap_test_benchmark'},
  'oracle': {'kind': 'distribution', 'note': 'Qiskit Statevector of the swap-test circuit, P(control=0)'}},
 {'task_id': 'jq_grover_success_probability',
  'domain': 'quantum',
  'entry_point': 'grover_success',
  'prompt': 'Write `grover_success(n_items, n_marked, k)` returning the probability of measuring a marked item after '
            'k Grover iterations on a uniform superposition over n_items items of which n_marked are marked (0 < '
            'n_marked <= n_items). Use only the Python standard library.',
  'visible_assert': 'assert abs(grover_success(4, 4, 0) - (1.0)) < 1e-6',
  'hidden_asserts': ['assert abs(grover_success(4, 4, 0) - (1.0)) < 1e-6',
                     'assert abs(grover_success(4, 1, 1) - (1.0)) < 1e-6',
                     'assert abs(grover_success(8, 1, 1) - (0.7812500000000001)) < 1e-6',
                     'assert abs(grover_success(8, 1, 2) - (0.9453124999999999)) < 1e-6',
                     'assert abs(grover_success(16, 1, 3) - (0.9613189697265625)) < 1e-6',
                     'assert abs(grover_success(16, 2, 0) - (0.12500000000000003)) < 1e-6',
                     'assert abs(grover_success(64, 3, 4) - (0.8531180962563668)) < 1e-6'],
  'reference_code': 'import math\n'
                    '\n'
                    '\n'
                    'def grover_success(n_items, n_marked, k):\n'
                    '    th = math.asin(math.sqrt(n_marked / n_items))\n'
                    '    return math.sin((2 * k + 1) * th) ** 2\n',
  'wrong_code': 'import math\n'
                '\n'
                '\n'
                'def grover_success(n_items, n_marked, k):\n'
                '    th = math.asin(n_marked / n_items)\n'
                '    return math.sin((2 * k + 1) * th) ** 2\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': 'run_tutorial_4_grover_logical_cats'},
  'oracle': {'kind': 'statevector',
             'note': 'Qiskit Statevector evolved by k Grover iterates (diagonal oracle + diffuser), N = 4, 8, 16'}},
 {'task_id': 'jq_grover_iterations',
  'domain': 'quantum',
  'entry_point': 'grover_iterations',
  'prompt': 'Write `grover_iterations(n_items, n_marked)` returning the number of Grover iterations floor(pi / '
            '(4*theta)), with theta = asin(sqrt(n_marked / n_items)), used before measuring. Use only the Python '
            'standard library.',
  'visible_assert': 'assert grover_iterations(1024, 1) == 25',
  'hidden_asserts': ['assert grover_iterations(1024, 1) == 25',
                     'assert grover_iterations(4, 1) == 1',
                     'assert grover_iterations(8, 1) == 2',
                     'assert grover_iterations(16, 1) == 3',
                     'assert grover_iterations(100, 7) == 2',
                     'assert grover_iterations(2, 1) == 0',
                     'assert grover_iterations(1000000, 1) == 785'],
  'reference_code': 'import math\n'
                    '\n'
                    '\n'
                    'def grover_iterations(n_items, n_marked):\n'
                    '    th = math.asin(math.sqrt(n_marked / n_items))\n'
                    '    return math.floor(math.pi / (4 * th))\n',
  'wrong_code': 'import math\n'
                '\n'
                '\n'
                'def grover_iterations(n_items, n_marked):\n'
                '    th = math.asin(math.sqrt(n_marked / n_items))\n'
                '    return round(math.pi / (4 * th))\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_classic_tutorials_baselines.py',
             'symbol': 'run_tutorial_4_grover_logical_cats'},
  'oracle': {'kind': 'reference_values', 'note': "formula from the tutorial's iteration count"}},
 {'task_id': 'jq_zeckendorf_bits',
  'domain': 'quantum',
  'entry_point': 'zeckendorf_bits',
  'prompt': 'Write `zeckendorf_bits(n)` for an integer n >= 0. Build the Fibonacci weights 1, 2, 3, 5, 8, ... by '
            'starting from [1, 2] and appending the sum of the last two while it is <= max(2, n); then go through '
            'the weights in descending order and greedily emit 1 (and subtract the weight) when the weight is <= the '
            'remainder, else 0. Return the list of bits. Use only the Python standard library.',
  'visible_assert': 'assert zeckendorf_bits(0) == [0, 0]',
  'hidden_asserts': ['assert zeckendorf_bits(0) == [0, 0]',
                     'assert zeckendorf_bits(1) == [0, 1]',
                     'assert zeckendorf_bits(4) == [1, 0, 1]',
                     'assert zeckendorf_bits(12) == [1, 0, 1, 0, 1]',
                     'assert zeckendorf_bits(20) == [1, 0, 1, 0, 1, 0]',
                     'assert zeckendorf_bits(100) == [1, 0, 0, 0, 0, 1, 0, 1, 0, 0]',
                     'assert zeckendorf_bits(2) == [1, 0]'],
  'reference_code': 'def zeckendorf_bits(n):\n'
                    '    w = [1, 2]\n'
                    '    while w[-1] + w[-2] <= max(2, n):\n'
                    '        w.append(w[-1] + w[-2])\n'
                    '    rem, bits = n, []\n'
                    '    for x in reversed(w):\n'
                    '        if x <= rem:\n'
                    '            bits.append(1)\n'
                    '            rem -= x\n'
                    '        else:\n'
                    '            bits.append(0)\n'
                    '    return bits\n',
  'wrong_code': 'def zeckendorf_bits(n):\n'
                '    w = [1, 2]\n'
                '    while w[-1] + w[-2] <= max(2, n):\n'
                '        w.append(w[-1] + w[-2])\n'
                '    rem, bits = n, []\n'
                '    for x in reversed(w):\n'
                '        if x < rem:\n'
                '            bits.append(1)\n'
                '            rem -= x\n'
                '        else:\n'
                '            bits.append(0)\n'
                '    return bits\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/four_domain_algorithms/run_four_domain_quantum_algorithms.py',
             'symbol': 'build_zeckendorf_weights + zeckendorf_encode'},
  'oracle': {'kind': 'repo_test',
             'note': "values equal the repo's zeckendorf_encode(n, build_zeckendorf_weights(n))"}},
 {'task_id': 'jq_modexp_orbit',
  'domain': 'quantum',
  'entry_point': 'modexp_orbit',
  'prompt': 'Write `modexp_orbit(a, n)` for coprime integers a and n > 1 (the modular-exponentiation oracle of '
            "Shor's algorithm). Return the list [a**0 mod n, a**1 mod n, ..., a**(r-1) mod n] where r is the "
            'multiplicative order of a modulo n (the smallest r >= 1 with a**r = 1 mod n). Use only the Python '
            'standard library.',
  'visible_assert': 'assert modexp_orbit(2, 15) == [1, 2, 4, 8]',
  'hidden_asserts': ['assert modexp_orbit(2, 15) == [1, 2, 4, 8]',
                     'assert modexp_orbit(7, 15) == [1, 7, 4, 13]',
                     'assert modexp_orbit(1, 15) == [1]',
                     'assert modexp_orbit(2, 5) == [1, 2, 4, 3]',
                     'assert modexp_orbit(3, 7) == [1, 3, 2, 6, 4, 5]',
                     'assert modexp_orbit(2, 21) == [1, 2, 4, 8, 16, 11]',
                     'assert modexp_orbit(4, 21) == [1, 4, 16]',
                     'assert modexp_orbit(5, 33) == [1, 5, 25, 26, 31, 23, 16, 14, 4, 20]'],
  'reference_code': 'def modexp_orbit(a, n):\n'
                    '    out, x = [1], a % n\n'
                    '    while x != 1:\n'
                    '        out.append(x)\n'
                    '        x = (x * a) % n\n'
                    '    return out\n',
  'wrong_code': 'def modexp_orbit(a, n):\n'
                '    out, x = [1], a % n\n'
                '    while x != 1 and len(out) <= n // 2:\n'
                '        out.append(x)\n'
                '        x = (x * a) % n\n'
                '    return out[: n // 2]\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/qrisp_shor_n15_a2.qasm',
             'symbol': 'Shor N=15, a=2 modular exponentiation'},
  'oracle': {'kind': 'reference_values',
             'note': "pow(a, x, n) table; a=2, n=15 matches the period 4 of the repo's qasm example"}},
 {'task_id': 'jq_shor_factors_from_period',
  'domain': 'quantum',
  'entry_point': 'factors_from_period',
  'prompt': 'Write `factors_from_period(a, r, n)`: given the order r of a modulo n, return the tuple (min, max) of '
            'gcd(a**(r/2) - 1, n) and gcd(a**(r/2) + 1, n) when r is even, a**(r/2) is not -1 mod n, and both gcds '
            'are nontrivial (not 1 and not n); otherwise return None. Use only the Python standard library.',
  'visible_assert': 'assert factors_from_period(2, 4, 15) == (3, 5)',
  'hidden_asserts': ['assert factors_from_period(2, 4, 15) == (3, 5)',
                     'assert factors_from_period(7, 4, 15) == (3, 5)',
                     'assert factors_from_period(14, 2, 15) == None',
                     'assert factors_from_period(2, 6, 21) == (3, 7)',
                     'assert factors_from_period(4, 3, 21) == None',
                     'assert factors_from_period(11, 2, 15) == (3, 5)',
                     'assert factors_from_period(13, 4, 35) == (5, 7)'],
  'reference_code': 'import math\n'
                    '\n'
                    '\n'
                    'def factors_from_period(a, r, n):\n'
                    '    if r % 2:\n'
                    '        return None\n'
                    '    x = pow(a, r // 2, n)\n'
                    '    if x == n - 1:\n'
                    '        return None\n'
                    '    g1, g2 = math.gcd(x - 1, n), math.gcd(x + 1, n)\n'
                    '    if g1 in (1, n) or g2 in (1, n):\n'
                    '        return None\n'
                    '    return (min(g1, g2), max(g1, g2))\n',
  'wrong_code': 'import math\n'
                '\n'
                '\n'
                'def factors_from_period(a, r, n):\n'
                '    if r % 2:\n'
                '        return None\n'
                '    x = pow(a, r // 2, n)\n'
                '    g1, g2 = math.gcd(x - 1, n), math.gcd(x + 1, n)\n'
                '    return (min(g1, g2), max(g1, g2))\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/qrisp_shor_n15_a2.qasm',
             'symbol': 'Shor N=15, a=2 classical post-processing'},
  'oracle': {'kind': 'reference_values', 'note': 'gcd post-processing; (3, 5) for a=2, r=4, n=15'}},
 {'task_id': 'jq_phase_estimation_distribution',
  'domain': 'quantum',
  'entry_point': 'qpe_distribution',
  'prompt': 'Write `qpe_distribution(phase, t)` returning the list of 2**t outcome probabilities of textbook quantum '
            'phase estimation with t counting qubits for an eigenphase `phase` in [0, 1) (eigenvalue '
            'exp(2*pi*i*phase)): P(j) = |(1/2**t) * sum_{k=0}^{2**t-1} exp(2*pi*i*k*(phase - j/2**t))|**2 for j = 0 '
            '.. 2**t - 1. Use only the Python standard library.',
  'visible_assert': 'assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, [1.0, '
                    '5.190525105387814e-33, 3.7493994566546427e-33, 1.370032088385024e-32])))(qpe_distribution(0.0, '
                    '2))',
  'hidden_asserts': ['assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, [1.0, '
                     '5.190525105387814e-33, 3.7493994566546427e-33, 1.370032088385024e-32])))(qpe_distribution(0.0, '
                     '2))',
                     'assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[5.190525105387814e-33, 1.0, 5.190525105387814e-33, '
                     '3.7493994566546427e-33])))(qpe_distribution(0.25, 2))',
                     'assert (lambda r: len(r) == 8 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[3.749399456654644e-33, 1.3096323621833204e-32, 5.95212187002079e-33, 5.585196838722983e-33, '
                     '1.0, 5.585196838722983e-33, 5.95212187002079e-33, '
                     '1.3096323621833204e-32])))(qpe_distribution(0.5, 3))',
                     'assert (lambda r: len(r) == 8 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[1.3096323621833204e-32, 5.95212187002079e-33, 5.585196838722983e-33, 1.0, '
                     '5.585196838722983e-33, 5.95212187002079e-33, 1.3096323621833204e-32, '
                     '3.749399456654644e-33])))(qpe_distribution(0.375, 3))',
                     'assert (lambda r: len(r) == 8 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[0.05653178107421713, 0.8769418571332078, 0.02619171080834744, 0.009336118724648878, '
                     '0.005968218925782885, 0.005431741607770806, 0.006799792004178861, '
                     '0.012798779721846265])))(qpe_distribution(0.1, 3))',
                     'assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[0.06249999999999997, 0.6997595264191647, 0.18749999999999992, '
                     '0.05024047358083553])))(qpe_distribution(0.3333333333333333, 2))',
                     'assert (lambda r: len(r) == 16 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[0.0039062499999999514, 0.0025027860364988984, 0.0018563755170384055, 0.0015332556344768303, '
                     '0.0013834311529059406, 0.001351659540496309, 0.0014273627992274554, 0.0016363973199733691, '
                     '0.0020619689257829086, 0.0029289555712719213, 0.00494341648714046, 0.011265524087369309, '
                     '0.055148349921310756, 0.875590197592712, 0.02476434800911987, '
                     '0.0076997214046754785])))(qpe_distribution(0.8, 4))'],
  'reference_code': 'import cmath\n'
                    'import math\n'
                    '\n'
                    '\n'
                    'def qpe_distribution(phase, t):\n'
                    '    m = 2 ** t\n'
                    '    out = []\n'
                    '    for j in range(m):\n'
                    '        s = sum(cmath.exp(2j * math.pi * k * (phase - j / m)) for k in range(m))\n'
                    '        out.append(abs(s / m) ** 2)\n'
                    '    return out\n',
  'wrong_code': 'import cmath\n'
                'import math\n'
                '\n'
                '\n'
                'def qpe_distribution(phase, t):\n'
                '    m = 2 ** t\n'
                '    out = []\n'
                '    for j in range(m):\n'
                "        jr = int(format(j, '0%db' % t)[::-1], 2) if t else 0\n"
                '        s = sum(cmath.exp(2j * math.pi * k * (phase - jr / m)) for k in range(m))\n'
                '        out.append(abs(s / m) ** 2)\n'
                '    return out\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/four_domain_algorithms/run_four_domain_quantum_algorithms.py',
             'symbol': 'simulate_regev_qft_dual_shots (QFT readout distributions)'},
  'oracle': {'kind': 'distribution', 'note': 'numpy: |inverse FFT of the phase-kickback register|^2'}},
 {'task_id': 'jq_wigner_origin_from_fock',
  'domain': 'quantum',
  'entry_point': 'wigner_origin',
  'prompt': 'Write `wigner_origin(fock_probs)` returning the Wigner function at the phase-space origin, W(0) = '
            '(1/pi) * sum_n (-1)**n * p_n, of a bosonic mode whose photon-number distribution is the list '
            '`fock_probs` (p_0, p_1, ...). Use only the Python standard library.',
  'visible_assert': 'assert abs(wigner_origin([0.5, 0.5]) - (0.0)) < 1e-6',
  'hidden_asserts': ['assert abs(wigner_origin([0.5, 0.5]) - (0.0)) < 1e-6',
                     'assert abs(wigner_origin([1.0]) - (0.3183098861837907)) < 1e-6',
                     'assert abs(wigner_origin([0, 1]) - (-0.3183098861837907)) < 1e-6',
                     'assert abs(wigner_origin([0.2, 0.3, 0.5]) - (0.12732395447351627)) < 1e-6',
                     'assert abs(wigner_origin([0.1, 0.2, 0.3, 0.4]) - (-0.06366197723675815)) < 1e-6',
                     'assert abs(wigner_origin([0, 0, 1]) - (0.3183098861837907)) < 1e-6'],
  'reference_code': 'import math\n'
                    '\n'
                    '\n'
                    'def wigner_origin(fock_probs):\n'
                    '    return sum((-1) ** n * p for n, p in enumerate(fock_probs)) / math.pi\n',
  'wrong_code': 'import math\n'
                '\n'
                '\n'
                'def wigner_origin(fock_probs):\n'
                '    return 2 * sum((-1) ** n * p for n, p in enumerate(fock_probs)) / math.pi\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_eth25_wigner_tomography_challenge.py',
             'symbol': 'build_displaced_parity_povms (parity measurement of the Wigner function)'},
  'oracle': {'kind': 'reference_values', 'note': 'QuTiP wigner(fock_dm mixture, [0], [0]) (default g = sqrt(2))'}},
 {'task_id': 'jq_coherent_fock_probs',
  'domain': 'quantum',
  'entry_point': 'coherent_fock_probs',
  'prompt': 'Write `coherent_fock_probs(alpha, nmax)` returning the list [P(0), ..., P(nmax)] of photon-number '
            'probabilities of the coherent state |alpha> (alpha may be complex): P(n) = exp(-|alpha|**2) '
            '|alpha|**(2n) / n!. Use only the Python standard library.',
  'visible_assert': 'assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, [1.0, 0.0, 0.0, '
                    '0.0])))(coherent_fock_probs(0, 3))',
  'hidden_asserts': ['assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, [1.0, 0.0, 0.0, '
                     '0.0])))(coherent_fock_probs(0, 3))',
                     'assert (lambda r: len(r) == 5 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[0.36787944117144233, 0.36787944117144233, 0.18393972058572117, 0.06131324019524039, '
                     '0.015328310048810098])))(coherent_fock_probs(1, 4))',
                     'assert (lambda r: len(r) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[0.36787944117144233, 0.36787944117144233, 0.18393972058572117])))(coherent_fock_probs(1j, 2))',
                     'assert (lambda r: len(r) == 6 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[0.01831563888873418, 0.07326255555493671, 0.14652511110987343, 0.19536681481316456, '
                     '0.19536681481316456, 0.15629345185053165])))(coherent_fock_probs(2, 5))',
                     'assert (lambda r: len(r) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[0.6065306597126333, 0.3032653298563167, 0.07581633246407919, '
                     '0.01263605541067987])))(coherent_fock_probs((0.5+0.5j), 3))',
                     'assert (lambda r: len(r) == 1 and all(abs(a - b) < 1e-6 for a, b in zip(r, '
                     '[0.00012340980408667956])))(coherent_fock_probs(3, 0))'],
  'reference_code': 'import math\n'
                    '\n'
                    '\n'
                    'def coherent_fock_probs(alpha, nmax):\n'
                    '    m = abs(alpha) ** 2\n'
                    '    return [math.exp(-m) * m ** n / math.factorial(n) for n in range(nmax + 1)]\n',
  'wrong_code': 'import math\n'
                '\n'
                '\n'
                'def coherent_fock_probs(alpha, nmax):\n'
                '    m = abs(alpha)\n'
                '    return [math.exp(-m) * m ** n / math.factorial(n) for n in range(nmax + 1)]\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/alice_bob_sdk_tutorials/run_eth25_wigner_tomography_challenge.py',
             'symbol': 'coherent-state probes of the Wigner tomography challenge'},
  'oracle': {'kind': 'statevector', 'note': 'QuTiP coherent(N=60, alpha) Fock populations'}},
 {'task_id': 'jq_cat_mean_photon_number',
  'domain': 'quantum',
  'entry_point': 'cat_mean_photon',
  'prompt': 'Write `cat_mean_photon(alpha, even)` returning the mean photon number of the normalised cat state '
            '|alpha> + |-alpha> (even=True) or |alpha> - |-alpha> (even=False), for real alpha > 0. Use only the '
            'Python standard library.',
  'visible_assert': 'assert abs(cat_mean_photon(5.0, True) - (25.0)) < 1e-6',
  'hidden_asserts': ['assert abs(cat_mean_photon(5.0, True) - (25.0)) < 1e-6',
                     'assert abs(cat_mean_photon(1.0, True) - (0.7615941559557649)) < 1e-6',
                     'assert abs(cat_mean_photon(1.0, False) - (1.3130352854993315)) < 1e-6',
                     'assert abs(cat_mean_photon(0.5, True) - (0.06122966560092728)) < 1e-6',
                     'assert abs(cat_mean_photon(0.5, False) - (1.0207470412683992)) < 1e-6',
                     'assert abs(cat_mean_photon(2.0, False) - (4.00268460160673)) < 1e-6',
                     'assert abs(cat_mean_photon(1.5, True) - (2.2005587581623307)) < 1e-6'],
  'reference_code': 'import math\n'
                    '\n'
                    '\n'
                    'def cat_mean_photon(alpha, even):\n'
                    '    m = alpha * alpha\n'
                    '    return m * math.tanh(m) if even else m / math.tanh(m)\n',
  'wrong_code': 'import math\n'
                '\n'
                '\n'
                'def cat_mean_photon(alpha, even):\n'
                '    m = alpha * alpha\n'
                '    return m / math.tanh(m) if even else m * math.tanh(m)\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/cat_noise_models/cat_noise_models.py',
             'symbol': 'cat qubits parameterised by alpha_sq (mean photon number)'},
  'oracle': {'kind': 'statevector', 'note': 'QuTiP expect(num(N=60), normalised cat ket)'}},
 {'task_id': 'jq_ising_basis_energy',
  'domain': 'quantum',
  'entry_point': 'ising_energy',
  'prompt': 'Write `ising_energy(bitstring, couplings, fields)` returning the energy <b|H|b> of a computational '
            'basis state for H = sum_{(i,j)} J_ij Z_i Z_j + sum_q h_q Z_q. `bitstring` is written Qiskit-style '
            '(rightmost character is qubit 0), Z has eigenvalue +1 on bit 0 and -1 on bit 1, `couplings` is a dict '
            '{(i, j): J_ij} and `fields` is the list [h_0, h_1, ...]. Use only the Python standard library.',
  'visible_assert': "assert abs(ising_energy('00', {(0, 1): 1.0}, [0.5, 0.5]) - (2.0)) < 1e-6",
  'hidden_asserts': ["assert abs(ising_energy('00', {(0, 1): 1.0}, [0.5, 0.5]) - (2.0)) < 1e-6",
                     "assert abs(ising_energy('01', {(0, 1): 1.0}, [0.5, -0.25]) - (-1.75)) < 1e-6",
                     "assert abs(ising_energy('10', {(0, 1): -2.0}, [1.0, 0.0]) - (3.0)) < 1e-6",
                     "assert abs(ising_energy('110', {(0, 1): 1.0, (1, 2): 1.0}, [0.0, 0.0, 0.3]) - (-0.3)) < 1e-6",
                     "assert abs(ising_energy('001', {(0, 2): 0.5}, [1.0, 2.0, 3.0]) - (3.5)) < 1e-6",
                     "assert abs(ising_energy('1111', {(0, 1): 1.0, (2, 3): -1.0}, [0.1, 0.2, 0.3, 0.4]) - (-1.0)) < "
                     '1e-6'],
  'reference_code': 'def ising_energy(bitstring, couplings, fields):\n'
                    '    n = len(bitstring)\n'
                    '    z = [1 - 2 * int(bitstring[n - 1 - q]) for q in range(n)]\n'
                    '    e = sum(j * z[a] * z[b] for (a, b), j in couplings.items())\n'
                    '    return e + sum(h * z[q] for q, h in enumerate(fields))\n',
  'wrong_code': 'def ising_energy(bitstring, couplings, fields):\n'
                '    n = len(bitstring)\n'
                '    z = [1 - 2 * int(bitstring[q]) for q in range(n)]\n'
                '    e = sum(j * z[a] * z[b] for (a, b), j in couplings.items())\n'
                '    return e + sum(h * z[q] for q, h in enumerate(fields))\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/qiskit_floor_callback/floor_callback.py',
             'symbol': 'build_qiskit26_ising_hamiltonian'},
  'oracle': {'kind': 'statevector', 'note': 'Qiskit SparsePauliOp expectation on Statevector.from_label(bitstring)'}},
 {'task_id': 'jq_heisenberg_bond_expectation',
  'domain': 'quantum',
  'entry_point': 'heisenberg_bond',
  'prompt': 'Write `heisenberg_bond(amps)` returning the real expectation of X0X1 + Y0Y1 + Z0Z1 on a normalised '
            'two-qubit statevector `amps` (4 complex amplitudes, little-endian: index = b0 + 2*b1). Use only the '
            'Python standard library.',
  'visible_assert': 'assert abs(heisenberg_bond([1, 0, 0, 0]) - (1.0)) < 1e-6',
  'hidden_asserts': ['assert abs(heisenberg_bond([1, 0, 0, 0]) - (1.0)) < 1e-6',
                     'assert abs(heisenberg_bond([0, 0.7071067811865476, -0.7071067811865476, 0]) - '
                     '(-3.000000000000001)) < 1e-6',
                     'assert abs(heisenberg_bond([0, 0.7071067811865476, 0.7071067811865476, 0]) - '
                     '(1.0000000000000002)) < 1e-6',
                     'assert abs(heisenberg_bond([0.7071067811865476, 0, 0, 0.7071067811865476]) - '
                     '(1.0000000000000002)) < 1e-6',
                     'assert abs(heisenberg_bond([0, 1, 0, 0]) - (-1.0)) < 1e-6',
                     'assert abs(heisenberg_bond([0.5, 0.5, 0.5, 0.5]) - (1.0)) < 1e-6',
                     'assert abs(heisenberg_bond([0, 0.6, 0.8j, 0]) - (-1.0)) < 1e-6'],
  'reference_code': 'def heisenberg_bond(amps):\n'
                    '    a = [complex(x) for x in amps]\n'
                    '    zz = abs(a[0]) ** 2 - abs(a[1]) ** 2 - abs(a[2]) ** 2 + abs(a[3]) ** 2\n'
                    '    flip = 2 * (a[1].conjugate() * a[2] + a[2].conjugate() * a[1]).real\n'
                    '    return zz + flip\n',
  'wrong_code': 'def heisenberg_bond(amps):\n'
                '    a = [complex(x) for x in amps]\n'
                '    zz = abs(a[0]) ** 2 - abs(a[1]) ** 2 - abs(a[2]) ** 2 + abs(a[3]) ** 2\n'
                '    flip = 2 * (a[0].conjugate() * a[3] + a[3].conjugate() * a[0]).real\n'
                '    return zz + flip\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/four_domain_algorithms/run_four_domain_quantum_algorithms.py',
             'symbol': '_pauli_bond_heisenberg_matrix'},
  'oracle': {'kind': 'statevector', 'note': "Qiskit SparsePauliOp(['XX','YY','ZZ']) expectation"}},
 {'task_id': 'jq_jordan_wigner_majorana',
  'domain': 'quantum',
  'entry_point': 'jw_majorana',
  'prompt': 'Write `jw_majorana(k, n)` returning the Jordan-Wigner Pauli string of Majorana operator gamma_k on n '
            'qubits (character q acts on qubit q): gamma_{2j} = Z on qubits 0..j-1, X on qubit j, I elsewhere; '
            'gamma_{2j+1} = the same with Y on qubit j. Use only the Python standard library.',
  'visible_assert': "assert jw_majorana(0, 1) == 'X'",
  'hidden_asserts': ["assert jw_majorana(0, 1) == 'X'",
                     "assert jw_majorana(1, 1) == 'Y'",
                     "assert jw_majorana(2, 2) == 'ZX'",
                     "assert jw_majorana(3, 4) == 'ZYII'",
                     "assert jw_majorana(7, 4) == 'ZZZY'",
                     "assert jw_majorana(4, 3) == 'ZZX'",
                     "assert jw_majorana(0, 4) == 'XIII'"],
  'reference_code': 'def jw_majorana(k, n):\n'
                    '    j = k // 2\n'
                    "    return 'Z' * j + ('X' if k % 2 == 0 else 'Y') + 'I' * (n - j - 1)\n",
  'wrong_code': 'def jw_majorana(k, n):\n'
                '    j = k // 2\n'
                "    return 'I' * j + ('X' if k % 2 == 0 else 'Y') + 'Z' * (n - j - 1)\n",
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/four_domain_algorithms/run_four_domain_quantum_algorithms.py',
             'symbol': 'build_jw_majorana_8'},
  'oracle': {'kind': 'stim_tableau',
             'note': "Stim: all pairs anticommute and match the repo's 8 matrices (qubit 0 = leftmost kron factor)"}},
 {'task_id': 'jq_entanglement_entropy_2q',
  'domain': 'quantum',
  'entry_point': 'entanglement_entropy',
  'prompt': 'Write `entanglement_entropy(amps)` returning the von Neumann entropy, in bits (log base 2), of the '
            'reduced state of qubit 0 for a normalised two-qubit pure state `amps` (4 complex amplitudes, '
            'little-endian: index = b0 + 2*b1). Use only the Python standard library.',
  'visible_assert': 'assert abs(entanglement_entropy([1, 0, 0, 0]) - (0.0)) < 1e-6',
  'hidden_asserts': ['assert abs(entanglement_entropy([1, 0, 0, 0]) - (0.0)) < 1e-6',
                     'assert abs(entanglement_entropy([0.7071067811865476, 0, 0, 0.7071067811865476]) - '
                     '(0.9999999999999999)) < 1e-6',
                     'assert abs(entanglement_entropy([0.6, 0, 0, 0.8]) - (0.9426831892554921)) < 1e-6',
                     'assert abs(entanglement_entropy([0.5, 0.5, 0.5, 0.5]) - (0.0)) < 1e-6',
                     'assert abs(entanglement_entropy([0, 0.7071067811865476, -0.7071067811865476, 0]) - '
                     '(0.9999999999999999)) < 1e-6',
                     'assert abs(entanglement_entropy([0.5, 0.5, 0.5, -0.5]) - (1.0)) < 1e-6',
                     'assert abs(entanglement_entropy([0.8, 0, 0.6j, 0]) - (0.0)) < 1e-6'],
  'reference_code': 'import math\n'
                    '\n'
                    '\n'
                    'def entanglement_entropy(amps):\n'
                    '    a = [complex(x) for x in amps]\n'
                    '    r00 = abs(a[0]) ** 2 + abs(a[2]) ** 2\n'
                    '    r01 = a[0] * a[1].conjugate() + a[2] * a[3].conjugate()\n'
                    '    r11 = abs(a[1]) ** 2 + abs(a[3]) ** 2\n'
                    '    disc = math.sqrt(max(0.0, (r00 - r11) ** 2 / 4 + abs(r01) ** 2))\n'
                    '    ent = 0.0\n'
                    '    for lam in ((r00 + r11) / 2 + disc, (r00 + r11) / 2 - disc):\n'
                    '        if lam > 1e-15:\n'
                    '            ent -= lam * math.log2(lam)\n'
                    '    return ent\n',
  'wrong_code': 'import math\n'
                '\n'
                '\n'
                'def entanglement_entropy(amps):\n'
                '    a = [complex(x) for x in amps]\n'
                '    r00 = abs(a[0]) ** 2 + abs(a[2]) ** 2\n'
                '    r01 = a[0] * a[1].conjugate() + a[2] * a[3].conjugate()\n'
                '    r11 = abs(a[1]) ** 2 + abs(a[3]) ** 2\n'
                '    disc = math.sqrt(max(0.0, (r00 - r11) ** 2 / 4 + abs(r01) ** 2))\n'
                '    ent = 0.0\n'
                '    for lam in ((r00 + r11) / 2 + disc, (r00 + r11) / 2 - disc):\n'
                '        if lam > 1e-15:\n'
                '            ent -= lam * math.log(lam)\n'
                '    return ent\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/four_domain_algorithms/run_four_domain_quantum_algorithms.py',
             'symbol': '_von_neumann_entropy_bits + _reduced_density_matrix'},
  'oracle': {'kind': 'statevector', 'note': 'QuTiP entropy_vn(ptrace(ket, 0), base=2)'}},
 {'task_id': 'jq_required_code_distance',
  'domain': 'quantum',
  'entry_point': 'required_distance',
  'prompt': 'Write `required_distance(p, p_th, target, prefactor=0.1)` returning the smallest odd distance d >= 1 '
            'such that prefactor * (p / p_th) ** ((d + 1) / 2) <= target, or None when p >= p_th. Use only the '
            'Python standard library.',
  'visible_assert': 'assert required_distance(0.001, 0.01, 1.0) == 1',
  'hidden_asserts': ['assert required_distance(0.001, 0.01, 1.0) == 1',
                     'assert required_distance(0.001, 0.01, 1e-06) == 11',
                     'assert required_distance(0.005, 0.01, 1e-09) == 53',
                     'assert required_distance(0.002, 0.01, 0.0001, 0.03) == 7',
                     'assert required_distance(0.01, 0.01, 0.001) == None',
                     'assert required_distance(0.0001, 0.01, 1e-12) == 11'],
  'reference_code': 'def required_distance(p, p_th, target, prefactor=0.1):\n'
                    '    if p >= p_th:\n'
                    '        return None\n'
                    '    d = 1\n'
                    '    while prefactor * (p / p_th) ** ((d + 1) / 2) > target:\n'
                    '        d += 2\n'
                    '    return d\n',
  'wrong_code': 'def required_distance(p, p_th, target, prefactor=0.1):\n'
                '    if p >= p_th:\n'
                '        return None\n'
                '    d = 1\n'
                '    while prefactor * (p / p_th) ** ((d + 1) / 2) > target:\n'
                '        d += 1\n'
                '    return d\n',
  'source': {'repo': 'xaviercallens/SocrateAI-Scientific-QuantumComputing',
             'commit': '8180e95ffbe7992ec92ebd86becf387462ab0d64',
             'path': 'solvers/cat_noise_models/cat_noise_models.py',
             'symbol': 'rep_cat_ler_2302_06639 ((d+1)/2 exponent of the logical error rate)'},
  'oracle': {'kind': 'reference_values', 'note': 'direct evaluation of the scaling law'}}]


def _ref(task_id: str) -> Any:
    import importlib.util
    from pathlib import Path
    import tempfile

    t = next(t for t in TASKS if t["task_id"] == task_id)
    with tempfile.TemporaryDirectory(prefix="junior_qc_ref_") as td:
        mod_path = Path(td) / f"{task_id}.py"
        mod_path.write_text(t["reference_code"], encoding="utf-8")
        spec = importlib.util.spec_from_file_location(f"_junior_qc_ref_{task_id}", mod_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"failed to build module spec for {task_id}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, t["entry_point"])


def _close(a: Any, b: Any, tol: float = 1e-6) -> bool:
    import numpy as np

    return bool(np.allclose(np.asarray(a, dtype=complex), np.asarray(b, dtype=complex), atol=tol, rtol=0))


def cross_checks() -> dict[str, str]:
    """Re-derive reference values with Qiskit, Stim, QuTiP, numpy or the source repo; AssertionError on any mismatch.

    Libraries are imported here only (never by the tasks). A task whose library or repo file is unavailable is left out
    of the returned dict. Built and run with /mnt/disks/disk-socrateai-local-1/junior_oracle_venv (qiskit 2.6.3,
    stim 1.16.0, qutip 5.2.3, numpy 2.2.6); the repo checks read JUNIOR_QC_SRC (default: the read-only clone at
    /mnt/disks/disk-socrateai-local-1/junior_qc_src, commit 8180e95).
    """
    import importlib.util
    import math
    import os

    import numpy as np

    out: dict[str, str] = {}
    s2 = 2 ** -0.5

    # ------------------------------------------------------------------ Qiskit
    try:
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import CRXGate
        from qiskit.quantum_info import Operator, Pauli, SparsePauliOp, Statevector
    except ImportError:
        QuantumCircuit = None  # noqa: N806
    if QuantumCircuit is not None:
        gate_lists = [["H"], [], ["X"], ["H", "S"], ["H", "SDG", "H"], ["H", "T", "H"], ["Y"], ["X", "S"], ["T", "H", "SDG", "Y", "S"]]

        def circ(gl: list[str]) -> Any:
            qc = QuantumCircuit(1)
            for g in gl:
                getattr(qc, g.lower())(0)
            return qc

        f = _ref("jq_single_qubit_state")
        for gl in gate_lists:
            assert _close(Statevector(circ(gl)).data, f(gl)), gl
        out["jq_single_qubit_state"] = f"qiskit Statevector equal on {len(gate_lists)} gate lists"
        f = _ref("jq_compose_single_qubit")
        for gl in gate_lists:
            assert _close(Operator(circ(gl)).data, f(gl)), gl
        out["jq_compose_single_qubit"] = f"qiskit Operator equal on {len(gate_lists)} gate lists"
        f = _ref("jq_ramsey_p1")
        for th in (0.0, 0.3, math.pi / 2, 2.0, -1.1, math.pi):
            qc = QuantumCircuit(1)
            qc.h(0)
            qc.rz(th, 0)
            qc.h(0)
            assert abs(Statevector(qc).probabilities()[1] - f(th)) < 1e-9
        out["jq_ramsey_p1"] = "qiskit h-rz-h P(1) equal on 6 angles"
        f = _ref("jq_bell_from_bits")
        for x in (0, 1):
            for z in (0, 1):
                qc = QuantumCircuit(2)
                qc.h(0)
                qc.cx(0, 1)
                if x:
                    qc.x(0)
                if z:
                    qc.z(0)
                assert _close(Statevector(qc).data, f(x, z)), (x, z)
        out["jq_bell_from_bits"] = "qiskit Statevector equal for the 4 (x, z)"
        f = _ref("jq_ghz_ideal_counts")
        for n in (1, 2, 3, 5):
            qc = QuantumCircuit(n)
            qc.h(0)
            for q in range(1, n):
                qc.cx(0, q)
            probs = Statevector(qc).probabilities_dict()
            c = f(n, 1000)
            assert set(probs) == set(c) and all(abs(probs[k] - c[k] / 1000) < 1e-9 for k in c)
        out["jq_ghz_ideal_counts"] = "qiskit GHZ probabilities_dict = counts/shots (even shots), n = 1, 2, 3, 5"
        states = [[s2, 0, 0, s2], [0, 1, 0, 0], [0.6, 0.8j], [0, 0, 0, 0, 0, 0, 1, 0], [0.5, 0.5, 0.5j, -0.5],
                  [0, 0.6, 0, 0, 0, 0, 0, 0.8], [0.5, 0.5, 0.5, 0.5]]
        f = _ref("jq_probabilities_little_endian")
        for v in states:
            p = Statevector(np.array(v, dtype=complex)).probabilities_dict()
            r = f(v)
            assert set(r) == {k for k, x in p.items() if x > 1e-12} and all(abs(r[k] - p[k]) < 1e-9 for k in r), v
        out["jq_probabilities_little_endian"] = f"qiskit probabilities_dict equal on {len(states)} states"
        f = _ref("jq_marginal_one")
        for v in states:
            sv = Statevector(np.array(v, dtype=complex))
            for q in range(sv.num_qubits):
                assert abs(sv.probabilities([q])[1] - f(v, q)) < 1e-9, (v, q)
        out["jq_marginal_one"] = "qiskit probabilities([q])[1] equal on every qubit of 7 states"
        f = _ref("jq_expect_pauli_string")
        rng = np.random.default_rng(20261223)
        n_cases = 0
        for n in (1, 2, 3):
            for _ in range(12):
                v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
                v = v / np.linalg.norm(v)
                lab = "".join(rng.choice(list("IXYZ"), size=n))
                assert abs(Statevector(v).expectation_value(Pauli(lab)).real - f(list(v), lab)) < 1e-9, lab
                n_cases += 1
        out["jq_expect_pauli_string"] = f"qiskit expectation_value(Pauli) equal on {n_cases} random states/labels"
        f = _ref("jq_crx_matrix")
        for th in (0.0, 0.7, math.pi / 2, math.pi, -2.0):
            qc = QuantumCircuit(2)
            qc.append(CRXGate(th), [0, 1])
            assert _close(Operator(qc).data, f(th)), th
        out["jq_crx_matrix"] = "qiskit Operator(crx(theta, 0, 1)) equal on 5 angles"
        f = _ref("jq_swap_test_p0")
        pairs = [([1, 0], [1, 0]), ([1, 0], [0, 1]), ([1, 0], [s2, s2]), ([0.6, 0.8], [0.8, 0.6]), ([s2, s2], [s2, -s2]),
                 ([0.6, 0.8j], [s2, 1j * s2])]
        for u, w in pairs:
            qc = QuantumCircuit(3)
            qc.h(0)
            qc.cswap(0, 1, 2)
            qc.h(0)
            sv = Statevector(np.kron(np.array(w, dtype=complex), np.kron(np.array(u, dtype=complex), [1, 0]))).evolve(qc)
            assert abs(sv.probabilities([0])[0] - f(u, w)) < 1e-9, (u, w)
        out["jq_swap_test_p0"] = f"qiskit swap-test circuit P(control=0) equal on {len(pairs)} state pairs"
        f = _ref("jq_grover_success_probability")
        n_cases = 0
        for nq, marked in ((2, [3]), (3, [5]), (4, [0, 9]), (4, [7])):
            dim = 2 ** nq
            oracle = np.diag([(-1.0 if i in marked else 1.0) for i in range(dim)])
            s = np.full(dim, dim ** -0.5)
            diff = 2 * np.outer(s, s) - np.eye(dim)
            g = Operator(diff @ oracle)
            for k in range(4):
                sv = Statevector(s)
                for _ in range(k):
                    sv = sv.evolve(g)
                p = sum(sv.probabilities()[m] for m in marked)
                assert abs(p - f(dim, len(marked), k)) < 1e-9, (nq, marked, k)
                n_cases += 1
        out["jq_grover_success_probability"] = f"qiskit Statevector Grover iterates equal on {n_cases} (N, M, k)"
        f = _ref("jq_ising_basis_energy")
        cases = [("00", {(0, 1): 1.0}, [0.5, 0.5]), ("01", {(0, 1): 1.0}, [0.5, -0.25]), ("110", {(0, 1): 1.0, (1, 2): 1.0}, [0.0, 0.0, 0.3]),
                 ("001", {(0, 2): 0.5}, [1.0, 2.0, 3.0]), ("1101", {(0, 1): 1.0, (2, 3): -1.0, (0, 3): 0.7}, [0.1, 0.2, 0.3, 0.4])]
        for bs, cpl, h in cases:
            n = len(bs)
            terms = [("".join("Z" if n - 1 - q in (a, b) else "I" for q in range(n)), j) for (a, b), j in cpl.items()]
            terms += [("".join("Z" if n - 1 - q == k else "I" for q in range(n)), hk) for k, hk in enumerate(h)]
            e = Statevector.from_label(bs).expectation_value(SparsePauliOp.from_list(terms)).real
            assert abs(e - f(bs, cpl, h)) < 1e-9, bs
        out["jq_ising_basis_energy"] = f"qiskit SparsePauliOp expectation on from_label states equal on {len(cases)} cases"
        f = _ref("jq_heisenberg_bond_expectation")
        op = SparsePauliOp(["XX", "YY", "ZZ"])
        for _ in range(10):
            v = rng.normal(size=4) + 1j * rng.normal(size=4)
            v = v / np.linalg.norm(v)
            assert abs(Statevector(v).expectation_value(op).real - f(list(v))) < 1e-9
        out["jq_heisenberg_bond_expectation"] = "qiskit SparsePauliOp(XX+YY+ZZ) expectation equal on 10 random states"

    # ------------------------------------------------------------------ Stim
    try:
        import stim
    except ImportError:
        stim = None
    if stim is not None:
        def ps_tuple(ps: Any) -> tuple:
            txt = str(ps)
            return ps.sign, txt.lstrip("+-i").replace("_", "I")

        f = _ref("jq_pauli_product_phase")
        pairs = [("XX", "XX"), ("X", "Y"), ("Y", "X"), ("XZ", "ZX"), ("XYZ", "YZX"), ("IZI", "XXX"), ("ZZ", "YY"), ("YIZ", "ZYI"), ("XYZY", "YXZZ")]
        for p, q in pairs:
            sign, s = ps_tuple(stim.PauliString(p) * stim.PauliString(q))
            ph, r = f(p, q)
            assert r == s and abs(ph - sign) < 1e-12, (p, q, sign, s, ph, r)
        out["jq_pauli_product_phase"] = f"stim PauliString product equal on {len(pairs)} pairs"
        f = _ref("jq_paulis_commute")
        cpairs = pairs + [("XI", "XZ"), ("XZZXI", "IXZZX"), ("YY", "ZI")]
        for p, q in cpairs:
            assert stim.PauliString(p).commutes(stim.PauliString(q)) == f(p, q), (p, q)
        out["jq_paulis_commute"] = f"stim commutes equal on {len(cpairs)} pairs"
        f = _ref("jq_pauli_symplectic")
        for p in ("XZ", "Y", "IIII", "XYZI", "YYY", "ZIXY"):
            xs, zs = stim.PauliString(p).to_numpy()
            assert (list(map(int, xs)), list(map(int, zs))) == f(p), p
        out["jq_pauli_symplectic"] = "stim to_numpy equal on 6 strings"

        def conj(gate: str, qubits: list[int], p: str) -> tuple:
            c = stim.Circuit(f"{gate} {' '.join(map(str, qubits))}\nI {len(p) - 1}")
            res = c.to_tableau()(stim.PauliString(p))
            sign, s = ps_tuple(res)
            return int(sign.real), s

        f = _ref("jq_cnot_conjugation")
        n_cases = 0
        for p in ("II", "XI", "IX", "ZI", "IZ", "YI", "IY", "XX", "XY", "YX", "YY", "ZY", "YZ", "XZ", "ZX", "ZZ"):
            for c, t in ((0, 1), (1, 0)):
                assert conj("CNOT", [c, t], p) == f(p, c, t), (p, c, t)
                n_cases += 1
        for p, c, t in (("IZX", 2, 0), ("YIZ", 0, 2), ("XYZY", 3, 1)):
            assert conj("CNOT", [c, t], p) == f(p, c, t), (p, c, t)
            n_cases += 1
        out["jq_cnot_conjugation"] = f"stim CNOT tableau conjugation equal on {n_cases} cases (all 2-qubit Paulis, both orientations)"
        for tid, gate in (("jq_hadamard_conjugation", "H"), ("jq_phase_gate_conjugation", "S")):
            f = _ref(tid)
            for p in ("X", "Y", "Z", "I", "XI", "ZZ", "IYX", "YZ", "ZYX"):
                for q in range(len(p)):
                    assert conj(gate, [q], p) == f(p, q), (tid, p, q)
            out[tid] = f"stim {gate} tableau conjugation equal on every qubit of 9 strings"
        f = _ref("jq_repetition_syndrome")
        for bits in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1, 1, 0], [1, 1], [1, 0, 1, 0, 1], [1, 1, 1, 0]):
            n = len(bits)
            c = stim.Circuit()
            for i, b in enumerate(bits):
                if b:
                    c.append("X", [i])
            for i in range(n - 1):
                c.append("CNOT", [i, n + i])
                c.append("CNOT", [i + 1, n + i])
            c.append("M", [n + i for i in range(n - 1)])
            shot = c.compile_sampler().sample(1)[0]
            assert [int(x) for x in shot] == f(bits), bits
        out["jq_repetition_syndrome"] = "stim parity-extraction circuit equal on 7 bit patterns"
        f = _ref("jq_majority_logical_error")
        for d, p in ((3, 0.1), (5, 0.2), (7, 0.3)):
            shots = 200_000
            c = stim.Circuit(f"X_ERROR({p}) {' '.join(map(str, range(d)))}\nM {' '.join(map(str, range(d)))}")
            s = c.compile_sampler(seed=20261223).sample(shots)
            mc = float(np.mean(s.sum(axis=1) * 2 > d))
            ex = f(d, p)
            assert abs(mc - ex) < 5 * math.sqrt(ex * (1 - ex) / shots) + 1e-4, (d, p, mc, ex)
        out["jq_majority_logical_error"] = "stim X_ERROR sampling (200k shots, seed 20261223) within 5 sigma for (3,0.1), (5,0.2), (7,0.3)"
        f = _ref("jq_rotated_surface_counts")
        for d in (3, 5, 7):
            c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=1)
            dat, xc, zc = f(d)
            # one round: every stabiliser measured once, then every data qubit measured once
            assert c.num_measurements == dat + xc + zc and len(c.get_final_qubit_coordinates()) == dat + xc + zc, d
        out["jq_rotated_surface_counts"] = "stim rotated_memory_z (rounds=1) measurements and used qubits = data + X + Z checks, d = 3, 5, 7"
        f = _ref("jq_repetition_memory_detectors")
        for d, r in ((3, 1), (3, 4), (5, 10), (7, 2), (2, 3)):
            c = stim.Circuit.generated("repetition_code:memory", distance=d, rounds=r)
            assert c.num_detectors == f(d, r), (d, r, c.num_detectors)
        out["jq_repetition_memory_detectors"] = "stim repetition_code:memory num_detectors equal on 5 (d, rounds)"
        f = _ref("jq_jordan_wigner_majorana")
        gam = [stim.PauliString(f(k, 4)) for k in range(8)]
        for a in range(8):
            for b in range(8):
                assert gam[a].commutes(gam[b]) == (a == b), (a, b)
        mats = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
        repo = [("X", "I", "I", "I"), ("Y", "I", "I", "I"), ("Z", "X", "I", "I"), ("Z", "Y", "I", "I"),
                ("Z", "Z", "X", "I"), ("Z", "Z", "Y", "I"), ("Z", "Z", "Z", "X"), ("Z", "Z", "Z", "Y")]  # build_jw_majorana_8
        for k in range(8):
            assert f(k, 4) == "".join(repo[k])
            m = np.eye(1)
            for ch in f(k, 4):
                m = np.kron(m, mats[ch])
            m_repo = np.eye(1)
            for ch in repo[k]:
                m_repo = np.kron(m_repo, mats[ch])
            assert _close(m, m_repo)
        out["jq_jordan_wigner_majorana"] = "stim: 8 Majoranas on 4 qubits pairwise anticommute; equal to the repo's build_jw_majorana_8 factors"

    # ------------------------------------------------------------------ QuTiP
    try:
        import qutip as qt
    except ImportError:
        qt = None
    if qt is not None:
        kets = [(1, 0), (0, 1), (s2, s2), (s2, 1j * s2), (s2, -1j * s2), (0.6, 0.8j), (0.8, -0.6), (0.6, 0.48 + 0.64j)]
        f = _ref("jq_bloch_coordinates")
        for a0, a1 in kets:
            k = qt.Qobj(np.array([[a0], [a1]], dtype=complex))
            exp = [qt.expect(op, k) for op in (qt.sigmax(), qt.sigmay(), qt.sigmaz())]
            assert _close(exp, f(a0, a1)), (a0, a1)
        out["jq_bloch_coordinates"] = f"qutip expect(sigma x/y/z) equal on {len(kets)} kets"
        f, g = _ref("jq_pure_state_fidelity"), _ref("jq_pure_trace_distance")
        for u in kets:
            for w in kets:
                ku = qt.Qobj(np.array([[u[0]], [u[1]]], dtype=complex))
                kw = qt.Qobj(np.array([[w[0]], [w[1]]], dtype=complex))
                assert abs(qt.fidelity(ku, kw) ** 2 - f(list(u), list(w))) < 1e-7, (u, w)
                assert abs(qt.tracedist(qt.ket2dm(ku), qt.ket2dm(kw)) - g(list(u), list(w))) < 1e-6, (u, w)
        out["jq_pure_state_fidelity"] = f"qutip fidelity**2 equal on {len(kets) ** 2} pairs"
        out["jq_pure_trace_distance"] = f"qutip tracedist equal on {len(kets) ** 2} pairs"
        f = _ref("jq_dephasing_channel")
        rhos = [[[1, 0], [0, 0]], [[0.5, 0.5], [0.5, 0.5]], [[0.5, -0.5j], [0.5j, 0.5]], [[0.36, 0.48], [0.48, 0.64]], [[0.7, 0.2 + 0.1j], [0.2 - 0.1j, 0.3]]]
        for rho in rhos:
            for p in (0.0, 0.1, 0.25, 0.5, 1.0):
                r = qt.Qobj(np.array(rho, dtype=complex))
                assert _close(((1 - p) * r + p * qt.sigmaz() * r * qt.sigmaz()).full(), f(rho, p))
        out["jq_dephasing_channel"] = "qutip (1-p) rho + p Z rho Z equal on 5 states x 5 p"
        f = _ref("jq_depolarized_bloch")
        for r in ((0, 0, 1), (1, 0, 0), (0.6, 0, 0.8), (0, -1, 0), (0.3, 0.4, -0.5)):
            for p in (0.0, 0.3, 0.75, 1.0):
                rho = 0.5 * (qt.qeye(2) + r[0] * qt.sigmax() + r[1] * qt.sigmay() + r[2] * qt.sigmaz())
                out_rho = (1 - p) * rho + p * qt.qeye(2) / 2
                exp = [qt.expect(op, out_rho) for op in (qt.sigmax(), qt.sigmay(), qt.sigmaz())]
                assert _close(exp, f(r, p)), (r, p)
        out["jq_depolarized_bloch"] = "qutip channel Bloch vector equal on 5 vectors x 4 p"
        f = _ref("jq_wigner_origin_from_fock")
        for probs in ([1.0], [0, 1], [0.5, 0.5], [0.2, 0.3, 0.5], [0.1, 0.2, 0.3, 0.4], [0, 0, 1]):
            rho = qt.Qobj(np.diag(np.array(probs + [0.0] * (10 - len(probs)), dtype=complex)))
            w = qt.wigner(rho, np.array([0.0]), np.array([0.0]))
            assert abs(float(np.ravel(w)[0]) - f(probs)) < 1e-9, probs
        out["jq_wigner_origin_from_fock"] = "qutip wigner(rho, 0, 0) (default g = sqrt 2) equal on 6 Fock mixtures"
        f = _ref("jq_coherent_fock_probs")
        for a in (0, 1, 1j, 2, 0.5 + 0.5j, 3):
            pops = np.abs(qt.coherent(80, a).full().ravel()) ** 2
            assert _close(pops[:8], f(a, 7)), a
        out["jq_coherent_fock_probs"] = "qutip coherent(80, alpha) populations equal for n <= 7 on 6 alphas"
        f = _ref("jq_cat_mean_photon_number")
        for a in (0.5, 1.0, 1.5, 2.0, 3.0):
            for even in (True, False):
                k = (qt.coherent(80, a) + (1 if even else -1) * qt.coherent(80, -a)).unit()
                assert abs(qt.expect(qt.num(80), k) - f(a, even)) < 1e-7, (a, even)
        out["jq_cat_mean_photon_number"] = "qutip <n> of normalised cats equal on 5 alphas x 2 parities"
        f = _ref("jq_entanglement_entropy_2q")
        rng = np.random.default_rng(7)
        vs = [np.array(v, dtype=complex) for v in ([1, 0, 0, 0], [s2, 0, 0, s2], [0.6, 0, 0, 0.8], [0.5, 0.5, 0.5, -0.5], [0.8, 0, 0.6j, 0])]
        vs += [(lambda x: x / np.linalg.norm(x))(rng.normal(size=4) + 1j * rng.normal(size=4)) for _ in range(5)]
        for v in vs:
            k = qt.Qobj(v.reshape(4, 1), dims=[[2, 2], [1, 1]])  # kron basis |b1 b0>: qubit 0 is the second factor
            assert abs(qt.entropy_vn(k.ptrace(1), base=2) - f(list(v))) < 1e-7
        out["jq_entanglement_entropy_2q"] = "qutip entropy_vn(ptrace(qubit 0), base 2) equal on 10 states"

    # ------------------------------------------------------------------ numpy
    f = _ref("jq_phase_estimation_distribution")
    for ph, t in ((0.0, 2), (0.25, 2), (0.5, 3), (0.375, 3), (0.1, 3), (1 / 3, 2), (0.8, 4), (0.123, 5)):
        m = 2 ** t
        reg = np.exp(2j * np.pi * np.arange(m) * ph)
        assert _close(np.abs(np.fft.fft(reg) / m) ** 2, f(ph, t), 1e-9), (ph, t)
    out["jq_phase_estimation_distribution"] = "numpy |FFT(kickback register)/M|^2 equal on 8 (phase, t)"

    # ------------------------------------------------------------------ source repo
    qc_src = os.environ.get("JUNIOR_QC_SRC", "/mnt/disks/disk-socrateai-local-1/junior_qc_src")
    cn = os.path.join(qc_src, "solvers/cat_noise_models/cat_noise_models.py")
    if os.path.exists(cn):
        spec = importlib.util.spec_from_file_location("junior_qc_cat_noise", cn)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        f = _ref("jq_cat_bitflip_probability")
        for a, px in ((0.1, 0.5), (1.0, 0.0), (4.0, 0.0), (2.5, 1e-3), (8.0, 1e-9), (0.3, 0.2)):
            assert abs(mod.cx_bitflip_prob(a, px) - f(a, px)) < 1e-15
        out["jq_cat_bitflip_probability"] = "repo cat_noise_models.cx_bitflip_prob equal on 6 inputs"
    eb = os.path.join(qc_src, "solvers/error_benchmark/bench_error_sims.py")
    fd = os.path.join(qc_src, "solvers/four_domain_algorithms/run_four_domain_quantum_algorithms.py")
    import ast

    def repo_fns(path: str, names: tuple[str, ...]) -> dict[str, Any]:
        from pathlib import Path
        import tempfile

        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        src = "import math\nfrom typing import Sequence\n\n" + ast.unparse(ast.Module(body=body, type_ignores=[])) + "\n"
        with tempfile.TemporaryDirectory(prefix="junior_qc_repo_") as td:
            mod_path = Path(td) / "qc_repo_extract.py"
            mod_path.write_text(src, encoding="utf-8")
            spec = importlib.util.spec_from_file_location("_junior_qc_repo_extract", mod_path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"failed to load extracted functions from {path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return {name: getattr(mod, name) for name in names}

    if os.path.exists(eb):
        ns = repo_fns(eb, ("exact_tail",))
        f = _ref("jq_majority_logical_error")
        for d in (1, 3, 5, 7, 9):
            for p in (0.0, 0.01, 0.1, 0.3, 0.5, 1.0):
                assert abs(ns["exact_tail"](d, p) - f(d, p)) < 1e-12
        out["jq_majority_logical_error"] = out.get("jq_majority_logical_error", "") + "; repo bench_error_sims.exact_tail equal on 30 (d, p)"
    if os.path.exists(fd):
        ns = repo_fns(fd, ("build_zeckendorf_weights", "zeckendorf_encode"))
        f = _ref("jq_zeckendorf_bits")
        for n in range(0, 300):
            assert ns["zeckendorf_encode"](n, ns["build_zeckendorf_weights"](n)) == f(n), n
        out["jq_zeckendorf_bits"] = "repo zeckendorf_encode(n, build_zeckendorf_weights(n)) equal for n < 300"
    return out
