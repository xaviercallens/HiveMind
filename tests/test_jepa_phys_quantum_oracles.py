#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for JEPA-X Step 4 (`JEPA-PhysLM` / rusty-SUNDIALS) & Step 5 (`JEPA-QuantumLM`) oracles."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import pytest
import physlm_sundials_oracle_verifier as phys  # noqa: E402
import quantumlm_oracle_verifier as qm  # noqa: E402


@pytest.mark.skipif(not phys.SCI_VENV_PYTHON.is_file(), reason="Disk-2 SymPy/SciPy scientific venv only on local T4 host")
def test_physlm_all_tasks_and_rusty_sundials_robertson() -> None:
    assert len(phys.PHYSICS_BENCHMARK_TASKS) == 19
    assert sum(1 for t in phys.PHYSICS_BENCHMARK_TASKS if t.split == "test") == 8
    for task in phys.PHYSICS_BENCHMARK_TASKS:
        good = phys.verify_physlm_task(task, task.reference_code)
        assert good["passed"] is True, f"Reference failed for {task.task_id}: {good}"
        bad = phys.verify_physlm_task(task, task.wrong_code)
        assert bad["passed"] is False, f"Wrong code passed for {task.task_id}: {bad}"
    sym = phys.physics_dimensional_symmetry("omega * dt + theta", seed=1)
    assert "w_freq_1" in sym and "h_step_1" in sym
    if phys.RUSTY_SUNDIALS_DIR.is_dir():
        local = phys.run_local_phys_sundials_checks()
        assert local["rusty_sundials_robertson"]["passed"] is True


@pytest.mark.skipif(not qm.SCI_VENV_PYTHON.is_file(), reason="Disk-2 Qiskit/Stim/QuTiP scientific venv only on local T4 host")
def test_quantumlm_all_tasks_qiskit_stim_qutip() -> None:
    assert len(qm.QUANTUM_BENCHMARK_TASKS) == 18
    assert sum(1 for t in qm.QUANTUM_BENCHMARK_TASKS if t.split == "test") == 8
    for task in qm.QUANTUM_BENCHMARK_TASKS:
        good = qm.verify_quantum_task(task, task.reference_code)
        assert good["passed"] is True, f"Reference failed for {task.task_id}: {good}"
        bad = qm.verify_quantum_task(task, task.wrong_code)
        assert bad["passed"] is False, f"Wrong code passed for {task.task_id}: {bad}"
    sym = qm.quantum_qubit_permutation_symmetry("qc.rz(theta, 0)", seed=2)
    assert "circ_q_2" in sym and "phi_rot_2" in sym
    if qm.QUANTUM_REPO_DIR.is_dir():
        local = qm.run_local_quantum_project_checks()
        assert local["quantum_computing_repo_present"] is True
        assert local["triangular_optimality_lean_present"] is True


def test_phys_and_quantum_symmetries_portable() -> None:
    assert "w_freq_1" in phys.physics_dimensional_symmetry("omega * dt", seed=1)
    assert "circ_q_2" in qm.quantum_qubit_permutation_symmetry("qc.rz(theta, 0)", seed=2)


def test_extract_python_code_preserves_outer_sig_with_nested_def_rhs() -> None:
    kepler = next(t for t in phys.PHYSICS_BENCHMARK_TASKS if t.task_id == "phys_test_kepler_conservation")
    body_only = "\n".join(kepler.reference_code.splitlines()[1:]) + "\n```"
    extracted = phys.extract_python_code(body_only, kepler.prompt)
    assert extracted.startswith("def integrate_kepler(")
    assert "    def rhs(t, y):" in extracted
    compile(extracted, "<kepler_test>", "exec")
