#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for JEPA-X Step 3 (`JEPA-BioLM`) BioPython + GUDHI TDA + Codon Symmetry Oracle."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import pytest
import biolm_oracle_verifier as bio  # noqa: E402


@pytest.mark.skipif(not bio.SCI_VENV_PYTHON.is_file(), reason="Disk-2 BioPython/GUDHI scientific venv only on local T4 host")
def test_biolm_oracle_all_tasks_and_local_genetic_tests() -> None:
    assert len(bio.BIO_BENCHMARK_TASKS) == 18
    assert sum(1 for t in bio.BIO_BENCHMARK_TASKS if t.split == "test") == 8
    for task in bio.BIO_BENCHMARK_TASKS:
        good = bio.verify_biolm_code_task(task, task.reference_code)
        assert good["passed"] is True, f"Reference failed for {task.task_id}: {good}"
        bad = bio.verify_biolm_code_task(task, task.wrong_code)
        assert bad["passed"] is False, f"Wrong code passed for {task.task_id}: {bad}"


def test_synonymous_codon_and_reverse_complement_symmetries() -> None:
    orf = "ATGTTTGGCCTGAAAGTGAGCTAA"
    syn = bio.synonymous_codon_rewrite(orf, seed=42)
    assert syn != orf
    assert bio.translate_dna_pure(orf) == bio.translate_dna_pure(syn)
    assert bio.reverse_complement_dna(bio.reverse_complement_dna(orf)) == orf
    if bio.GENETIC_REPO_DIR.is_dir() and bio.SCI_VENV_PYTEST.is_file():
        local = bio.run_local_genetic_project_tests()
        assert local["present"] is True and local["pytest_passed"] is True and local["tests_passed_count"] >= 20
