#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Expanded Amendment B2 Oncology/Bioinformatics task bank for JEPA-BioLM (36 tasks: 12 train + 12 validation + 12 test_ext).

Closes two JEPA-BioLM audit findings documented in `SocrateAI-Scientific-Oncology-Epigenetics`
(`docs/JEPA-BIOLM-INTEGRATION-2026-12.md`) and `HiveMind` Amendment B2 (`PR #1161`, `PR #1173`, `PR #1178`):
  1. Zero contamination with Amendment B1 (`d3e0aeb`, 11 seen functions) or the 8 historical BioLM test tasks:
     all 36 tasks derive from standalone bioinformatics, survival, meta-analysis, dual-null, single-cell,
     and provenance algorithms implemented in post-`d3e0aeb` Oncology Loops 1-10.
  2. Length-matched, non-placeholder semantic near-miss negatives: unlike `build_biolm_b2_tasks.py`'s trivial
     `return None` stub, every `wrong_code` is a realistic single-bug bioinformatics failure (wrong risk-set
     inequality, unweighted pseudobulk mean, missing `+1` Phipson-Smyth floor, `ddof=0` vs `1`, Stage `I`
     matched before `IV`, `1/se` instead of `1/se**2`, missing intercept, inverted `S_cross`, etc.) with
     tight code-length deconfounding (`|AUROC_len - 0.50| <= 0.08`) and compact bodies (`< 220` tokens,
     safely below `train_jepa_x_biolm_b1.py`'s `max_comp_tokens=288`).
  3. 100% pure Python stdlib (`math`, `re`, `statistics`): executes deterministically under `python3 -I` on
     any CPU CI runner without optional BioPython, SciPy, or GUDHI wheels.

Reuses the exact `BioBenchmarkTask` dataclass from `scripts/biolm_oracle_verifier.py` and exports both:
  - `hivemind.jepa_x.biolm_b2_tasks.v1` JSON (`--export-b2-json`) for `scripts/train_jepa_x_biolm_b2.py`.
  - Oracle-labelled candidate JSONL (`--export-candidates-jsonl`) compatible with PR #1177/#1180/#1182
    (`score_jepa_x2_honest_auroc.py`, `train_jepa_x2_nearmiss_dpo_t4.py`).
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Sequence

_SCRIPTS = str(Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from biolm_oracle_verifier import BIO_BENCHMARK_TASKS, BioBenchmarkTask  # noqa: E402

ONCOLOGY_CONTAMINATION_COMMIT = "d3e0aeb"
CONTAMINATED_FUNCTIONS_D3E0AEB: frozenset[str] = frozenset(
    {
        "frailty_log",
        "weight",
        "gamma",
        "sensitivity",
        "cells_for_fraction",
        "shrunk_factor",
        "from_biology",
        "bh_fdr",
        "initiation_from_tissue",
        "observed_expected",
    }
)
DEDUP_THRESHOLD = 0.85

BIO_B2_TASK_META: dict[str, dict[str, str]] = {}


def _b(
    task_id: str,
    split: str,
    category: str,
    title: str,
    sig: str,
    desc: str,
    ref: str,
    wrong: str,
    harness: str,
    *,
    source_loop: str,
    source_ref: str,
    critique: str,
) -> BioBenchmarkTask:
    prompt = f"Write `{sig}` using Python stdlib only: {desc}\n```python\ndef {sig}:\n"
    BIO_B2_TASK_META[task_id] = {
        "source_loop": source_loop,
        "source_ref": source_ref,
        "critique": critique,
        "split": split,
        "category": category,
    }
    return BioBenchmarkTask(
        task_id=task_id,
        split=split,
        category=category,
        title=title,
        prompt=prompt,
        reference_code=ref,
        wrong_code=wrong,
        test_harness=harness,
    )


BIO_B2_TASKS: tuple[BioBenchmarkTask, ...] = (
    # ======================== TRAIN SPLIT (12 tasks) ========================
    _b(
        "biob2_train_roman_ajcc_stage",
        "train",
        "clinical_curation",
        "Parse AJCC Roman/numeric tumor stage to 1..4 (0 if invalid)",
        "parse_ajcc_stage(raw: str) -> int",
        "return integer 1..4 for AJCC stages I/II/III/IV (with optional 'STAGE' prefix or A/B/C suffix), else 0.",
        (
            "def parse_ajcc_stage(raw: str) -> int:\n"
            "    tok = raw.strip().upper().replace('STAGE', '').strip()\n"
            "    for prefix, num in (('IV', 4), ('4', 4), ('III', 3), ('3', 3), ('II', 2), ('2', 2), ('I', 1), ('1', 1)):\n"
            "        if tok.startswith(prefix) and tok not in ('I/II NOS',):\n"
            "            return num\n"
            "    return 0\n"
        ),
        (
            "def parse_ajcc_stage(raw: str) -> int:\n"
            "    tok = raw.strip().upper().replace('STAGE', '').strip()\n"
            "    for prefix, num in (('I', 1), ('1', 1), ('II', 2), ('2', 2), ('III', 3), ('3', 3), ('IV', 4), ('4', 4)):\n"
            "        if tok.startswith(prefix) and tok not in ('I/II NOS',):\n"
            "            return num\n"
            "    return 0\n"
        ),
        (
            "assert parse_ajcc_stage('STAGE IVB') == 4\n"
            "assert parse_ajcc_stage('stage iiia') == 3\n"
            "assert parse_ajcc_stage('II') == 2\n"
            "assert parse_ajcc_stage('STAGE IA') == 1\n"
            "assert parse_ajcc_stage('[Not Available]') == 0\n"
            "assert parse_ajcc_stage('I/II NOS') == 0\n"
        ),
        source_loop="Loop 6/10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::parse_roman_stage",
        critique="Checks prefix 'I' before 'IV'/'III'/'II', silently collapsing Stages II-IV to Stage 1.",
    ),
    _b(
        "biob2_train_colon_sidedness",
        "train",
        "clinical_curation",
        "Map colon anatomical site label to proximal/distal/unknown",
        "colon_sidedness(site: str) -> str",
        "return 'proximal' for cecum/ceceum/ascending/ascendens/hepatic/hepatica/transverse/transversum, 'distal' for descending/descendens/sigmoid/sigmoideum/splenic/rectum, else 'unknown'.",
        (
            "def colon_sidedness(site: str) -> str:\n"
            "    low = site.strip().lower()\n"
            "    prox = ('cecum', 'ceceum', 'ascend', 'hepatic', 'transvers')\n"
            "    dist = ('descend', 'sigmoid', 'splenic', 'rectum')\n"
            "    if any(k in low for k in prox):\n"
            "        return 'proximal'\n"
            "    if any(k in low for k in dist):\n"
            "        return 'distal'\n"
            "    return 'unknown'\n"
        ),
        (
            "def colon_sidedness(site: str) -> str:\n"
            "    low = site.strip().lower()\n"
            "    prox = ('cecum', 'ceceum', 'ascend', 'hepatic')\n"
            "    dist = ('descend', 'sigmoid', 'splenic', 'rectum', 'transvers')\n"
            "    if any(k in low for k in prox):\n"
            "        return 'proximal'\n"
            "    if any(k in low for k in dist):\n"
            "        return 'distal'\n"
            "    return 'unknown'\n"
        ),
        (
            "assert colon_sidedness('Ceceum') == 'proximal'\n"
            "assert colon_sidedness('Colon Transversum') == 'proximal'\n"
            "assert colon_sidedness('Flexura Hepatica') == 'proximal'\n"
            "assert colon_sidedness('Colon Sigmoideum') == 'distal'\n"
            "assert colon_sidedness('Rectum') == 'distal'\n"
            "assert colon_sidedness('NA') == 'unknown'\n"
        ),
        source_loop="Loop 10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::load_silu_nonmsi_full",
        critique="Misclassifies transverse colon as distal instead of proximal (embryologic midgut boundary).",
    ),
    _b(
        "biob2_train_log2_tpm_clamp",
        "train",
        "expression_norm",
        "Compute clamped log2(max(0, x) + 1) expression vector",
        "log2_tpm_plus_one(values: list[float]) -> list[float]",
        "clamp negative entries to 0.0 and return [log2(v + 1.0)] for each value.",
        (
            "import math\n"
            "def log2_tpm_plus_one(values: list[float]) -> list[float]:\n"
            "    out = []\n"
            "    for v in values:\n"
            "        clamped = v if v > 0.0 else 0.0\n"
            "        out.append(math.log2(clamped + 1.0))\n"
            "    return out\n"
        ),
        (
            "import math\n"
            "def log2_tpm_plus_one(values: list[float]) -> list[float]:\n"
            "    out = []\n"
            "    for v in values:\n"
            "        clamped = v if v > 0.0 else 0.0\n"
            "        out.append(math.log(clamped + 1.0))\n"
            "    return out\n"
        ),
        (
            "res = log2_tpm_plus_one([-2.5, 0.0, 1.0, 3.0, 7.0])\n"
            "exp = [0.0, 0.0, 1.0, 2.0, 3.0]\n"
            "assert all(abs(a - b) < 1e-9 for a, b in zip(res, exp))\n"
        ),
        source_loop="Loop 7/8/10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::load_tcga_coadread_mss_full",
        critique="Uses natural log (ln) instead of base-2 log2, shrinking fold-change magnitudes by ln(2).",
    ),
    _b(
        "biob2_train_cpm_normalize",
        "train",
        "expression_norm",
        "Convert raw gene counts into Counts Per Million (CPM)",
        "counts_to_cpm(counts: list[float]) -> list[float]",
        "return c / total * 1e6 for each non-negative count, or all 0.0 if library total <= 0.",
        (
            "def counts_to_cpm(counts: list[float]) -> list[float]:\n"
            "    total = float(sum(c for c in counts if c > 0.0))\n"
            "    if total <= 0.0:\n"
            "        return [0.0 for _ in counts]\n"
            "    scale = 1_000_000.0 / total\n"
            "    return [float(c) * scale if c > 0.0 else 0.0 for c in counts]\n"
        ),
        (
            "def counts_to_cpm(counts: list[float]) -> list[float]:\n"
            "    total = float(sum(c for c in counts if c > 0.0))\n"
            "    if total <= 0.0:\n"
            "        return [0.0 for _ in counts]\n"
            "    scale = 1_000_000.0 / (total + 1_000_000.0)\n"
            "    return [float(c) * scale if c > 0.0 else 0.0 for c in counts]\n"
        ),
        (
            "r = counts_to_cpm([25, 75, 0])\n"
            "assert abs(r[0] - 250000.0) < 1e-6 and abs(r[1] - 750000.0) < 1e-6 and r[2] == 0.0\n"
            "assert counts_to_cpm([0, 0]) == [0.0, 0.0]\n"
        ),
        source_loop="Loop 3/4",
        source_ref="sim/mbd2_kcc07_breast_replay.py",
        critique="Adds 1e6 to the library-size denominator, shrinking CPM well below 1e6 total.",
    ),
    _b(
        "biob2_train_zscore_sample",
        "train",
        "stats_transform",
        "Sample z-score (ddof=1) with constant-vector guard",
        "zscore_sample(values: list[float]) -> list[float]",
        "standardize with sample SD (ddof=1); return all 0.0 if len < 2 or SD <= 1e-12.",
        (
            "import math\n"
            "def zscore_sample(values: list[float]) -> list[float]:\n"
            "    n = len(values)\n"
            "    if n < 2:\n"
            "        return [0.0] * n\n"
            "    mu = sum(values) / n\n"
            "    var = sum((x - mu) ** 2 for x in values) / (n - 1)\n"
            "    sd = math.sqrt(var)\n"
            "    return [0.0] * n if sd <= 1e-12 else [(x - mu) / sd for x in values]\n"
        ),
        (
            "import math\n"
            "def zscore_sample(values: list[float]) -> list[float]:\n"
            "    n = len(values)\n"
            "    if n < 2:\n"
            "        return [0.0] * n\n"
            "    mu = sum(values) / n\n"
            "    var = sum((x - mu) ** 2 for x in values) / n\n"
            "    sd = math.sqrt(var)\n"
            "    return [0.0] * n if sd <= 1e-12 else [(x - mu) / sd for x in values]\n"
        ),
        (
            "z = zscore_sample([2.0, 4.0, 6.0])\n"
            "assert abs(z[0] + 1.0) < 1e-9 and abs(z[1]) < 1e-9 and abs(z[2] - 1.0) < 1e-9\n"
            "assert zscore_sample([5.0, 5.0, 5.0]) == [0.0, 0.0, 0.0]\n"
            "assert zscore_sample([3.0]) == [0.0]\n"
        ),
        source_loop="Loop 5-10",
        source_ref="sim/singlecell_crc_icb_compartments.py::zscore_vec",
        critique="Divides variance by n (ddof=0) instead of n-1 (ddof=1), inflating standardized scores.",
    ),
    _b(
        "biob2_train_phipson_smyth_p",
        "train",
        "dual_null_stats",
        "Exact Phipson-Smyth upper-tail permutation p-value",
        "phipson_smyth_upper_p(obs: float, null_vals: list[float]) -> float",
        "return (1 + count(v >= obs)) / (len(null_vals) + 1) so p is never zero.",
        (
            "def phipson_smyth_upper_p(obs: float, null_vals: list[float]) -> float:\n"
            "    b = len(null_vals)\n"
            "    exceed = sum(1 for v in null_vals if v >= obs)\n"
            "    return float(1 + exceed) / float(b + 1)\n"
        ),
        (
            "def phipson_smyth_upper_p(obs: float, null_vals: list[float]) -> float:\n"
            "    b = len(null_vals)\n"
            "    exceed = sum(1 for v in null_vals if v > obs)\n"
            "    return float(exceed) / float(b if b > 0 else 1)\n"
        ),
        (
            "assert abs(phipson_smyth_upper_p(5.0, [1.0, 2.0, 3.0, 4.0]) - 0.2) < 1e-9\n"
            "assert abs(phipson_smyth_upper_p(4.0, [1.0, 2.0, 3.0, 4.0]) - 0.4) < 1e-9\n"
            "assert phipson_smyth_upper_p(99.0, [0.0] * 1999) > 0.0\n"
        ),
        source_loop="Loop 5-10",
        source_ref="sim/singlecell_crc_icb_compartments.py::paired_delta_dual_null",
        critique="Drops the +1 pseudo-count and uses strict '>', producing illegal p=0.0.",
    ),
    _b(
        "biob2_train_sc_atomic_comp",
        "train",
        "single_cell",
        "Map single-cell (cell_type, cell_subtype) to disjoint atomic compartment",
        "map_crc_compartment(cell_type: str, cell_subtype: str) -> str",
        "map to Epi, CD8, CD4 (CD4+/Tfh/Th17/Treg), OtherT_NK, Myeloid, B, Stromal, or Other.",
        (
            "def map_crc_compartment(cell_type: str, cell_subtype: str) -> str:\n"
            "    cd4 = {'CD4+ T cells', 'T follicular helper cells', 'T helper 17 cells', 'Regulatory T cells'}\n"
            "    if cell_type == 'Epithelial cells':\n"
            "        return 'Epi'\n"
            "    if cell_subtype == 'CD8+ T cells':\n"
            "        return 'CD8'\n"
            "    if cell_subtype in cd4:\n"
            "        return 'CD4'\n"
            "    if cell_type == 'T cells':\n"
            "        return 'OtherT_NK'\n"
            "    return {'Myeloids': 'Myeloid', 'B cells': 'B', 'Stromal cells': 'Stromal'}.get(cell_type, 'Other')\n"
        ),
        (
            "def map_crc_compartment(cell_type: str, cell_subtype: str) -> str:\n"
            "    cd4 = {'CD4+ T cells', 'T follicular helper cells', 'T helper 17 cells', 'Regulatory T cells'}\n"
            "    if cell_type == 'Epithelial cells':\n"
            "        return 'Epi'\n"
            "    if cell_type == 'T cells':\n"
            "        return 'OtherT_NK'\n"
            "    if cell_subtype == 'CD8+ T cells':\n"
            "        return 'CD8'\n"
            "    if cell_subtype in cd4:\n"
            "        return 'CD4'\n"
            "    return {'Myeloids': 'Myeloid', 'B cells': 'B', 'Stromal cells': 'Stromal'}.get(cell_type, 'Other')\n"
        ),
        (
            "assert map_crc_compartment('T cells', 'CD8+ T cells') == 'CD8'\n"
            "assert map_crc_compartment('T cells', 'T follicular helper cells') == 'CD4'\n"
            "assert map_crc_compartment('T cells', 'NK cells') == 'OtherT_NK'\n"
            "assert map_crc_compartment('Epithelial cells', 'CMS2') == 'Epi'\n"
            "assert map_crc_compartment('Stromal cells', 'Myofibroblasts') == 'Stromal'\n"
        ),
        source_loop="Loop 9",
        source_ref="sim/singlecell_crc_icb_compartments.py::_map_crc_atomic_comp",
        critique="Checks coarse cell_type=='T cells' before cell_subtype, misrouting all CD8/CD4 cells to OtherT_NK.",
    ),
    _b(
        "biob2_train_sparse_tsv_row",
        "train",
        "single_cell",
        "Parse sparse single-cell TSV row stripping optional trailing tab",
        "parse_sparse_gene_row(line: str, n_cells: int, strip_trailing: bool = False) -> tuple[str, list[tuple[int, float]], bool]",
        "strip CRLF (and optional single trailing tab), validate n_cells columns, skip '0'/'0.00', return (gene, [(col, val)], ok).",
        (
            "def parse_sparse_gene_row(line: str, n_cells: int, strip_trailing: bool = False) -> tuple[str, list[tuple[int, float]], bool]:\n"
            "    s = line.rstrip('\\r\\n')\n"
            "    if strip_trailing and s.endswith('\\t'):\n"
            "        s = s[:-1]\n"
            "    parts = s.split('\\t')\n"
            "    if len(parts) != n_cells + 1:\n"
            "        return parts[0] if parts else '', [], False\n"
            "    nz = [(i, float(tok)) for i, tok in enumerate(parts[1:]) if tok not in ('0', '0.00')]\n"
            "    return parts[0], [(i, v) for i, v in nz if v != 0.0], True\n"
        ),
        (
            "def parse_sparse_gene_row(line: str, n_cells: int, strip_trailing: bool = False) -> tuple[str, list[tuple[int, float]], bool]:\n"
            "    s = line.rstrip('\\r\\n')\n"
            "    if strip_trailing and s.endswith('\\t'):\n"
            "        s = s[:-1]\n"
            "    parts = s.split('\\t')\n"
            "    if len(parts) != n_cells + 1:\n"
            "        return parts[0] if parts else '', [], False\n"
            "    nz = [(i, float(tok)) for i, tok in enumerate(parts[1:]) if not tok.startswith('0')]\n"
            "    return parts[0], [(i, v) for i, v in nz if v != 0.0], True\n"
        ),
        (
            "g, nz, ok = parse_sparse_gene_row('CD8A\\t0.00\\t0.45\\t0\\t2.5\\t\\n', 4, True)\n"
            "assert ok and g == 'CD8A' and nz == [(1, 0.45), (3, 2.5)]\n"
            "assert parse_sparse_gene_row('BAD\\t1\\t2\\n', 3, False)[2] is False\n"
        ),
        source_loop="Loop 9",
        source_ref="sim/singlecell_crc_icb_compartments.py::parse_sparse_tsv_line",
        critique="Skips tokens starting with '0', silently dropping all fractional expression values like 0.45.",
    ),
    _b(
        "biob2_train_tcga_patient_dedup",
        "train",
        "clinical_curation",
        "Deduplicate TCGA barcodes preferring primary -01 over metastatic -06",
        "dedup_tcga_barcodes(barcodes: list[str]) -> list[int]",
        "keep one column index per 12-char TCGA patient ID (preferring '-01' over others, preserving ascending index order).",
        (
            "def dedup_tcga_barcodes(barcodes: list[str]) -> list[int]:\n"
            "    best: dict[str, tuple[int, int]] = {}\n"
            "    for idx, sid in enumerate(barcodes):\n"
            "        pid = sid[:12]\n"
            "        prio = 0 if sid.endswith('-01') else 1\n"
            "        if pid not in best or prio < best[pid][0]:\n"
            "            best[pid] = (prio, idx)\n"
            "    return sorted(idx for _, idx in best.values())\n"
        ),
        (
            "def dedup_tcga_barcodes(barcodes: list[str]) -> list[int]:\n"
            "    best: dict[str, tuple[int, int]] = {}\n"
            "    for idx, sid in enumerate(barcodes):\n"
            "        pid = sid[:12]\n"
            "        prio = 1 if sid.endswith('-01') else 0\n"
            "        if pid not in best or prio < best[pid][0]:\n"
            "            best[pid] = (prio, idx)\n"
            "    return sorted(idx for _, idx in best.values())\n"
        ),
        (
            "bcs = ['TCGA-ER-A19T-06', 'TCGA-AA-0001-01', 'TCGA-ER-A19T-01']\n"
            "assert dedup_tcga_barcodes(bcs) == [1, 2]\n"
        ),
        source_loop="Loop 10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::load_tcga_pancancer_cohort",
        critique="Inverts priority so metastatic '-06' overrides primary '-01' for duplicate patients.",
    ),
    _b(
        "biob2_train_msi_mantis_call",
        "train",
        "molecular_subtype",
        "Call MSI status from MANTIS score and TCGA subtype",
        "call_msi_status(mantis: str, subtype: str) -> bool | None",
        "if mantis numeric: True iff >= 0.4; else True if 'MSI' in subtype, False if subtype in {CIN,GS,POLE} suffixes, else None.",
        (
            "def call_msi_status(mantis: str, subtype: str) -> bool | None:\n"
            "    ms = mantis.strip()\n"
            "    if ms not in ('', 'NA'):\n"
            "        return float(ms) >= 0.4\n"
            "    sub = subtype.strip().upper()\n"
            "    if 'MSI' in sub:\n"
            "        return True\n"
            "    if sub.endswith(('_CIN', '_GS', '_POLE')):\n"
            "        return False\n"
            "    return None\n"
        ),
        (
            "def call_msi_status(mantis: str, subtype: str) -> bool | None:\n"
            "    ms = mantis.strip()\n"
            "    if ms not in ('', 'NA'):\n"
            "        return float(ms) > 0.4\n"
            "    sub = subtype.strip().upper()\n"
            "    if 'MSI' in sub:\n"
            "        return True\n"
            "    if sub.endswith(('_CIN', '_GS', '_POLE')):\n"
            "        return None\n"
            "    return False\n"
        ),
        (
            "assert call_msi_status('0.40', '') is True\n"
            "assert call_msi_status('0.32', 'COAD_MSI') is False\n"
            "assert call_msi_status('NA', 'COAD_MSI') is True\n"
            "assert call_msi_status('', 'READ_CIN') is False\n"
            "assert call_msi_status('NA', '') is None\n"
        ),
        source_loop="Loop 6/7/10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::load_tcga_coadread_mss_full",
        critique="Uses strict '>' at 0.4 boundary and swaps False/None for unknown vs non-MSI subtypes.",
    ),
    _b(
        "biob2_train_b2m_low_tertile",
        "train",
        "biomarker_strata",
        "Select sorted indices of bottom-third B2M-low patients",
        "bottom_tertile_indices(values: list[float]) -> list[int]",
        "return ascending indices of the k = max(1, len(values) // 3) lowest values (tie-break by smaller index); [] if empty.",
        (
            "def bottom_tertile_indices(values: list[float]) -> list[int]:\n"
            "    n = len(values)\n"
            "    if n == 0:\n"
            "        return []\n"
            "    k = max(1, n // 3)\n"
            "    order = sorted(range(n), key=lambda i: (values[i], i))\n"
            "    return sorted(order[:k])\n"
        ),
        (
            "def bottom_tertile_indices(values: list[float]) -> list[int]:\n"
            "    n = len(values)\n"
            "    if n == 0:\n"
            "        return []\n"
            "    k = max(1, n // 3)\n"
            "    order = sorted(range(n), key=lambda i: (values[i], i), reverse=True)\n"
            "    return sorted(order[:k])\n"
        ),
        (
            "assert bottom_tertile_indices([5.0, 1.0, 4.0, 2.0, 9.0, 3.0]) == [1, 3]\n"
            "assert bottom_tertile_indices([3.0, 1.0]) == [1]\n"
            "assert bottom_tertile_indices([]) == []\n"
        ),
        source_loop="Loop 8",
        source_ref="sim/icb_treated_b2m_cd40_response.py",
        critique="Sorts descending, selecting B2M-high patients instead of the bottom-third B2M-low stratum.",
    ),
    _b(
        "biob2_train_oncograph_leak_check",
        "train",
        "provenance_audit",
        "Check train/test population overlap table for leakage",
        "check_population_leak(train_pops: list[str], test_pops: list[str], overlaps: dict[tuple[str, str], str]) -> str",
        "return 'error' if any pair matches or is labeled 'same'/'partial', 'warn' if any pair lacks a record, else 'ok'.",
        (
            "def check_population_leak(train_pops: list[str], test_pops: list[str], overlaps: dict[tuple[str, str], str]) -> str:\n"
            "    status = 'ok'\n"
            "    for a in train_pops:\n"
            "        for b in test_pops:\n"
            "            if a == b:\n"
            "                return 'error'\n"
            "            rel = overlaps.get((a, b)) or overlaps.get((b, a))\n"
            "            if rel in ('same', 'partial'):\n"
            "                return 'error'\n"
            "            if rel != 'none_known':\n"
            "                status = 'warn'\n"
            "    return status\n"
        ),
        (
            "def check_population_leak(train_pops: list[str], test_pops: list[str], overlaps: dict[tuple[str, str], str]) -> str:\n"
            "    status = 'ok'\n"
            "    for a in train_pops:\n"
            "        for b in test_pops:\n"
            "            rel = overlaps.get((a, b)) or overlaps.get((b, a))\n"
            "            if rel in ('same', 'partial'):\n"
            "                return 'error'\n"
            "            if rel != 'none_known':\n"
            "                status = 'warn'\n"
            "    return status\n"
        ),
        (
            "assert check_population_leak(['p1'], ['p1'], {}) == 'error'\n"
            "assert check_population_leak(['p1'], ['p2'], {('p2', 'p1'): 'partial'}) == 'error'\n"
            "assert check_population_leak(['p1'], ['p2'], {}) == 'warn'\n"
            "assert check_population_leak(['p1'], ['p2'], {('p1', 'p2'): 'none_known'}) == 'ok'\n"
        ),
        source_loop="Loop 5-10",
        source_ref="ontology/oncograph.py",
        critique="Omits identical-population check (a == b), downgrading direct self-leakage to 'warn'.",
    ),
    # ======================== VALIDATION SPLIT (12 tasks — B2 >= 12 gate) ========================
    _b(
        "biob2_val_average_ranks",
        "validation",
        "rank_stats",
        "Compute 1-based tie-averaged midranks",
        "average_ranks(values: list[float]) -> list[float]",
        "return 1-based midranks with ties assigned their arithmetic mean rank.",
        (
            "def average_ranks(values: list[float]) -> list[float]:\n"
            "    n = len(values)\n"
            "    order = sorted(range(n), key=lambda i: values[i])\n"
            "    ranks = [0.0] * n\n"
            "    i = 0\n"
            "    while i < n:\n"
            "        j = i\n"
            "        while j + 1 < n and values[order[j + 1]] == values[order[i]]:\n"
            "            j += 1\n"
            "        mid = 0.5 * (i + j) + 1.0\n"
            "        for k in range(i, j + 1):\n"
            "            ranks[order[k]] = mid\n"
            "        i = j + 1\n"
            "    return ranks\n"
        ),
        (
            "def average_ranks(values: list[float]) -> list[float]:\n"
            "    n = len(values)\n"
            "    order = sorted(range(n), key=lambda i: values[i])\n"
            "    ranks = [0.0] * n\n"
            "    i = 0\n"
            "    while i < n:\n"
            "        j = i\n"
            "        while j + 1 < n and values[order[j + 1]] == values[order[i]]:\n"
            "            j += 1\n"
            "        mid = float(i + 1)\n"
            "        for k in range(i, j + 1):\n"
            "            ranks[order[k]] = mid\n"
            "        i = j + 1\n"
            "    return ranks\n"
        ),
        (
            "assert average_ranks([10, 20, 20, 30]) == [1.0, 2.5, 2.5, 4.0]\n"
            "assert average_ranks([5, 5, 5]) == [2.0, 2.0, 2.0]\n"
            "assert average_ranks([3, 1, 2]) == [3.0, 1.0, 2.0]\n"
        ),
        source_loop="Loop 5-10",
        source_ref="sim/singlecell_crc_icb_compartments.py::auroc_score",
        critique="Assigns competition min-rank (i+1) instead of averaged midrank on ties.",
    ),
    _b(
        "biob2_val_auroc_mann_whitney",
        "validation",
        "classification_metrics",
        "Exact tie-aware Mann-Whitney AUROC",
        "auroc_mann_whitney(scores: list[float], labels: list[int]) -> float",
        "return tie-aware AUROC (0.5 credit for tied scores); return float('nan') if only one class is present.",
        (
            "def auroc_mann_whitney(scores: list[float], labels: list[int]) -> float:\n"
            "    pos = [s for s, y in zip(scores, labels) if y == 1]\n"
            "    neg = [s for s, y in zip(scores, labels) if y == 0]\n"
            "    if not pos or not neg:\n"
            "        return float('nan')\n"
            "    wins = 0.0\n"
            "    for p in pos:\n"
            "        for q in neg:\n"
            "            wins += 1.0 if p > q else (0.5 if p == q else 0.0)\n"
            "    return wins / (len(pos) * len(neg))\n"
        ),
        (
            "def auroc_mann_whitney(scores: list[float], labels: list[int]) -> float:\n"
            "    pos = [s for s, y in zip(scores, labels) if y == 1]\n"
            "    neg = [s for s, y in zip(scores, labels) if y == 0]\n"
            "    if not pos or not neg:\n"
            "        return float('nan')\n"
            "    wins = 0.0\n"
            "    for p in pos:\n"
            "        for q in neg:\n"
            "            wins += 1.0 if p >= q else 0.0\n"
            "    return wins / (len(pos) * len(neg))\n"
        ),
        (
            "import math\n"
            "assert abs(auroc_mann_whitney([0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1]) - 0.5) < 1e-9\n"
            "assert abs(auroc_mann_whitney([0.1, 0.4, 0.4, 0.9], [0, 0, 1, 1]) - 0.875) < 1e-9\n"
            "assert math.isnan(auroc_mann_whitney([1.0, 2.0], [1, 1]))\n"
        ),
        source_loop="Loop 5-9",
        source_ref="sim/singlecell_crc_icb_compartments.py::auroc_score",
        critique="Awards full 1.0 credit on tied scores (p >= q), inflating constant-score AUROC to 1.0.",
    ),
    _b(
        "biob2_val_auroc_trapezoid",
        "validation",
        "classification_metrics",
        "Exact ROC trapezoidal AUROC over grouped score thresholds",
        "auroc_trapezoid(scores: list[float], labels: list[int]) -> float",
        "group tied descending thresholds, compute (FPR, TPR) points from (0,0), and integrate by trapezoids.",
        (
            "def auroc_trapezoid(scores: list[float], labels: list[int]) -> float:\n"
            "    n1 = sum(1 for y in labels if y == 1)\n"
            "    n0 = sum(1 for y in labels if y == 0)\n"
            "    if n1 == 0 or n0 == 0:\n"
            "        return float('nan')\n"
            "    pairs = sorted(zip(scores, labels), key=lambda x: -x[0])\n"
            "    tp = fp = prev_fpr = prev_tpr = auc = i = 0.0\n"
            "    idx = 0\n"
            "    while idx < len(pairs):\n"
            "        thr = pairs[idx][0]\n"
            "        while idx < len(pairs) and pairs[idx][0] == thr:\n"
            "            tp += 1.0 if pairs[idx][1] == 1 else 0.0\n"
            "            fp += 1.0 if pairs[idx][1] == 0 else 0.0\n"
            "            idx += 1\n"
            "        fpr, tpr = fp / n0, tp / n1\n"
            "        auc += (fpr - prev_fpr) * 0.5 * (tpr + prev_tpr)\n"
            "        prev_fpr, prev_tpr = fpr, tpr\n"
            "    return auc\n"
        ),
        (
            "def auroc_trapezoid(scores: list[float], labels: list[int]) -> float:\n"
            "    n1 = sum(1 for y in labels if y == 1)\n"
            "    n0 = sum(1 for y in labels if y == 0)\n"
            "    if n1 == 0 or n0 == 0:\n"
            "        return float('nan')\n"
            "    pairs = sorted(zip(scores, labels), key=lambda x: -x[0])\n"
            "    tp = fp = prev_fpr = prev_tpr = auc = i = 0.0\n"
            "    idx = 0\n"
            "    while idx < len(pairs):\n"
            "        thr = pairs[idx][0]\n"
            "        while idx < len(pairs) and pairs[idx][0] == thr:\n"
            "            tp += 1.0 if pairs[idx][1] == 1 else 0.0\n"
            "            fp += 1.0 if pairs[idx][1] == 0 else 0.0\n"
            "            idx += 1\n"
            "        fpr, tpr = fp / n0, tp / n1\n"
            "        auc += (fpr - prev_fpr) * tpr\n"
            "        prev_fpr, prev_tpr = fpr, tpr\n"
            "    return auc\n"
        ),
        (
            "assert abs(auroc_trapezoid([0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1]) - 0.5) < 1e-12\n"
            "assert abs(auroc_trapezoid([0.1, 0.4, 0.4, 0.9], [0, 0, 1, 1]) - 0.875) < 1e-12\n"
        ),
        source_loop="Loop 5-10",
        source_ref="sim/cross_cohort_crc_wnt_cyt.py",
        critique="Uses right-rectangle area (dFPR * tpr) instead of trapezoidal average, inflating tied AUROC.",
    ),
    _b(
        "biob2_val_random_panel_null_share",
        "validation",
        "dual_null_stats",
        "Compute random-panel null share percentage above 0.5 chance",
        "random_panel_null_share_pct(obs_auroc: float, null_mean_auroc: float) -> float | None",
        "return 100.0 * (null_mean_auroc - 0.5) / (obs_auroc - 0.5), or None if |obs_auroc - 0.5| <= 1e-12.",
        (
            "def random_panel_null_share_pct(obs_auroc: float, null_mean_auroc: float) -> float | None:\n"
            "    denom = obs_auroc - 0.5\n"
            "    if abs(denom) <= 1e-12:\n"
            "        return None\n"
            "    return 100.0 * (null_mean_auroc - 0.5) / denom\n"
        ),
        (
            "def random_panel_null_share_pct(obs_auroc: float, null_mean_auroc: float) -> float | None:\n"
            "    denom = obs_auroc\n"
            "    if abs(denom) <= 1e-12:\n"
            "        return None\n"
            "    return 100.0 * null_mean_auroc / denom\n"
        ),
        (
            "assert abs(random_panel_null_share_pct(0.9, 0.46) - (-10.0)) < 1e-9\n"
            "assert abs(random_panel_null_share_pct(0.7, 0.6) - 50.0) < 1e-9\n"
            "assert random_panel_null_share_pct(0.5, 0.48) is None\n"
        ),
        source_loop="Loop 5/7",
        source_ref="sim/crc_rnaseq_crossplatform_stroma.py",
        critique="Omits subtracting the 0.5 chance baseline, reporting ~51% instead of -10% null share.",
    ),
    _b(
        "biob2_val_cell_weighted_pseudobulk",
        "validation",
        "single_cell",
        "Exact cell-count-weighted union pseudobulk mean",
        "cell_weighted_mean(buckets: list[tuple[float, int]], min_cells: int = 1) -> float | None",
        "given (sum_expr, n_cells) buckets, return sum(sum_expr)/sum(n_cells), or None if total cells < min_cells.",
        (
            "def cell_weighted_mean(buckets: list[tuple[float, int]], min_cells: int = 1) -> float | None:\n"
            "    tot_cells = sum(n for _, n in buckets if n > 0)\n"
            "    if tot_cells < min_cells:\n"
            "        return None\n"
            "    tot_sum = sum(s for s, n in buckets if n > 0)\n"
            "    return float(tot_sum) / float(tot_cells)\n"
        ),
        (
            "def cell_weighted_mean(buckets: list[tuple[float, int]], min_cells: int = 1) -> float | None:\n"
            "    tot_cells = sum(n for _, n in buckets if n > 0)\n"
            "    if tot_cells < min_cells:\n"
            "        return None\n"
            "    means = [float(s) / float(n) for s, n in buckets if n > 0]\n"
            "    return sum(means) / float(len(means))\n"
        ),
        (
            "assert abs(cell_weighted_mean([(20.0, 10), (120.0, 30)], 15) - 3.5) < 1e-9\n"
            "assert cell_weighted_mean([(20.0, 10)], 15) is None\n"
        ),
        source_loop="Loop 9",
        source_ref="sim/singlecell_crc_icb_compartments.py::build_crc_compartment_matrix",
        critique="Takes unweighted average of bucket means instead of cell-count-weighted union mean.",
    ),
    _b(
        "biob2_val_matched_expr_pool",
        "validation",
        "dual_null_stats",
        "Select k expression-matched non-target background genes",
        "matched_gene_pool(gene_means: dict[str, float], target_val: float, exclude: set[str], k: int) -> list[str]",
        "return k nearest genes not in exclude sorted by (abs(mean - target_val), gene_name).",
        (
            "def matched_gene_pool(gene_means: dict[str, float], target_val: float, exclude: set[str], k: int) -> list[str]:\n"
            "    cands = [g for g in gene_means if g not in exclude]\n"
            "    cands.sort(key=lambda g: (abs(gene_means[g] - target_val), g))\n"
            "    return cands[:k]\n"
        ),
        (
            "def matched_gene_pool(gene_means: dict[str, float], target_val: float, exclude: set[str], k: int) -> list[str]:\n"
            "    cands = list(gene_means.keys())\n"
            "    cands.sort(key=lambda g: (abs(gene_means[g] - target_val), g))\n"
            "    return cands[:k]\n"
        ),
        (
            "gm = {'CD8A': 5.0, 'G1': 5.1, 'G2': 4.8, 'G3': 9.0, 'G4': 4.9}\n"
            "assert matched_gene_pool(gm, 5.0, {'CD8A'}, 2) == ['G1', 'G4']\n"
        ),
        source_loop="Loop 5-10",
        source_ref="sim/singlecell_crc_icb_compartments.py::build_matched_pools",
        critique="Forgets to exclude target genes, leaking target genes directly into the random-panel null.",
    ),
    _b(
        "biob2_val_maf_nonsilent_drivers",
        "validation",
        "genomics_maf",
        "Extract unique patients carrying non-silent MAF driver mutations",
        "nonsilent_driver_patients(rows: list[tuple[str, str, str]], driver_gene: str) -> list[str]",
        "from (gene, variant_class, barcode) rows, return sorted unique 12-char patient IDs for driver_gene excluding Silent/Intron/3'UTR/5'UTR/3'Flank/5'Flank/IGR/RNA.",
        (
            "def nonsilent_driver_patients(rows: list[tuple[str, str, str]], driver_gene: str) -> list[str]:\n"
            "    silent = {'Silent', 'Intron', \"3'UTR\", \"5'UTR\", \"3'Flank\", \"5'Flank\", 'IGR', 'RNA'}\n"
            "    hits = {bc[:12] for g, vc, bc in rows if g == driver_gene and vc not in silent}\n"
            "    return sorted(hits)\n"
        ),
        (
            "def nonsilent_driver_patients(rows: list[tuple[str, str, str]], driver_gene: str) -> list[str]:\n"
            "    silent = {'Intron', \"3'UTR\", \"5'UTR\", \"3'Flank\", \"5'Flank\", 'IGR', 'RNA'}\n"
            "    hits = {bc[:12] for g, vc, bc in rows if g == driver_gene and vc not in silent}\n"
            "    return sorted(hits)\n"
        ),
        (
            "rows = [('KRAS', 'Missense_Mutation', 'TCGA-AA-0001-01'), ('KRAS', 'Silent', 'TCGA-AA-0002-01'), "
            "('KRAS', 'Missense_Mutation', 'TCGA-AA-0001-06'), ('BRAF', 'Missense_Mutation', 'TCGA-AA-0003-01')]\n"
            "assert nonsilent_driver_patients(rows, 'KRAS') == ['TCGA-AA-0001']\n"
        ),
        source_loop="Loop 8/10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::parse_maf_drivers",
        critique="Omits 'Silent' from the excluded MAF classes, mislabeling synonymous variants as driver mutations.",
    ),
    _b(
        "biob2_val_meta_fixed_effect",
        "validation",
        "meta_analysis",
        "Inverse-variance fixed-effect meta-analysis (beta_fe, se_fe)",
        "meta_fixed_effect(betas: list[float], ses: list[float]) -> tuple[float, float]",
        "compute w_i = 1/se_i**2, beta_fe = sum(w*b)/sum(w), se_fe = 1/sqrt(sum(w)).",
        (
            "import math\n"
            "def meta_fixed_effect(betas: list[float], ses: list[float]) -> tuple[float, float]:\n"
            "    ws = [1.0 / (s * s) for s in ses]\n"
            "    sw = sum(ws)\n"
            "    b_fe = sum(w * b for w, b in zip(ws, betas)) / sw\n"
            "    return b_fe, math.sqrt(1.0 / sw)\n"
        ),
        (
            "import math\n"
            "def meta_fixed_effect(betas: list[float], ses: list[float]) -> tuple[float, float]:\n"
            "    ws = [1.0 / s for s in ses]\n"
            "    sw = sum(ws)\n"
            "    b_fe = sum(w * b for w, b in zip(ws, betas)) / sw\n"
            "    return b_fe, math.sqrt(1.0 / sw)\n"
        ),
        (
            "b, se = meta_fixed_effect([0.0, 1.0], [0.5, 1.0])\n"
            "assert abs(b - 0.8 * 0.0 - 0.2 * 1.0) < 1e-9\n"
            "assert abs(se - (1.0 / 5.0) ** 0.5) < 1e-9\n"
        ),
        source_loop="Loop 10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::meta_analyze_log_hr",
        critique="Weights by 1/SE instead of inverse variance 1/SE**2, distorting both pooled estimate and SE.",
    ),
    _b(
        "biob2_val_cochran_q_i2",
        "validation",
        "meta_analysis",
        "Compute Cochran's Q and Higgins I^2 (%) heterogeneity",
        "cochran_q_and_i2(betas: list[float], ses: list[float]) -> tuple[float, float]",
        "return (Q, I2_pct) where I2_pct = max(0.0, (Q - (k - 1)) / Q) * 100.0 (0.0 if k <= 1 or Q <= 0).",
        (
            "def cochran_q_and_i2(betas: list[float], ses: list[float]) -> tuple[float, float]:\n"
            "    k = len(betas)\n"
            "    if k <= 1:\n"
            "        return 0.0, 0.0\n"
            "    ws = [1.0 / (s * s) for s in ses]\n"
            "    b_fe = sum(w * b for w, b in zip(ws, betas)) / sum(ws)\n"
            "    q = sum(w * (b - b_fe) ** 2 for w, b in zip(ws, betas))\n"
            "    i2 = max(0.0, (q - (k - 1)) / q) * 100.0 if q > 0.0 else 0.0\n"
            "    return q, i2\n"
        ),
        (
            "def cochran_q_and_i2(betas: list[float], ses: list[float]) -> tuple[float, float]:\n"
            "    k = len(betas)\n"
            "    if k <= 1:\n"
            "        return 0.0, 0.0\n"
            "    ws = [1.0 / (s * s) for s in ses]\n"
            "    b_fe = sum(w * b for w, b in zip(ws, betas)) / sum(ws)\n"
            "    q = sum(w * (b - b_fe) ** 2 for w, b in zip(ws, betas))\n"
            "    i2 = max(0.0, (q - k) / q) * 100.0 if q > 0.0 else 0.0\n"
            "    return q, i2\n"
        ),
        (
            "q0, i20 = cochran_q_and_i2([-0.2, -0.2, -0.2], [0.1, 0.1, 0.1])\n"
            "assert abs(q0) < 1e-9 and abs(i20) < 1e-9\n"
            "q1, i21 = cochran_q_and_i2([-0.5, 0.0, 0.5], [0.1, 0.1, 0.1])\n"
            "assert abs(q1 - 50.0) < 1e-6 and abs(i21 - 96.0) < 1e-6\n"
        ),
        source_loop="Loop 10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::meta_analyze_log_hr",
        critique="Uses k instead of k-1 degrees of freedom in Higgins I^2 numerator.",
    ),
    _b(
        "biob2_val_paired_sign_flip_stat",
        "validation",
        "dual_null_stats",
        "Deterministic paired sign-flip mean delta and upper-tail p-value",
        "paired_sign_flip_p(a: list[float], b: list[float], sign_rows: list[list[int]]) -> tuple[float, float]",
        "compute obs = mean(a_i - b_i) and p = (1 + count(mean(s_i * d_i) >= obs)) / (len(sign_rows) + 1).",
        (
            "def paired_sign_flip_p(a: list[float], b: list[float], sign_rows: list[list[int]]) -> tuple[float, float]:\n"
            "    diffs = [x - y for x, y in zip(a, b)]\n"
            "    n = len(diffs)\n"
            "    obs = sum(diffs) / n\n"
            "    ge = 0\n"
            "    for srow in sign_rows:\n"
            "        if sum(s * d for s, d in zip(srow, diffs)) / n >= obs:\n"
            "            ge += 1\n"
            "    return obs, (1.0 + ge) / (len(sign_rows) + 1.0)\n"
        ),
        (
            "def paired_sign_flip_p(a: list[float], b: list[float], sign_rows: list[list[int]]) -> tuple[float, float]:\n"
            "    diffs = [x - y for x, y in zip(a, b)]\n"
            "    n = len(diffs)\n"
            "    obs = sum(diffs) / n\n"
            "    ge = 0\n"
            "    for srow in sign_rows:\n"
            "        if abs(sum(s * d for s, d in zip(srow, diffs)) / n) >= obs:\n"
            "            ge += 1\n"
            "    return obs, (1.0 + ge) / (len(sign_rows) + 1.0)\n"
        ),
        (
            "signs = [[1, 1], [1, -1], [-1, 1], [-1, -1]]\n"
            "obs, p = paired_sign_flip_p([2.0, 4.0], [1.0, 1.0], signs)\n"
            "assert abs(obs - 2.0) < 1e-9 and abs(p - 0.4) < 1e-9\n"
        ),
        source_loop="Loop 8/9",
        source_ref="sim/singlecell_crc_icb_compartments.py::paired_delta_dual_null",
        critique="Wraps null statistic in abs(), turning a pre-registered one-sided directional test two-sided.",
    ),
    _b(
        "biob2_val_spearman_constant_guard",
        "validation",
        "rank_stats",
        "Tie-aware Spearman rank correlation with constant-vector guard",
        "spearman_corr(x: list[float], y: list[float]) -> float",
        "compute tie-averaged Spearman rho; return 0.0 if len < 3 or either vector has zero variance.",
        (
            "import math\n"
            "def spearman_corr(x: list[float], y: list[float]) -> float:\n"
            "    n = len(x)\n"
            "    if n < 3:\n"
            "        return 0.0\n"
            "    def _rk(v):\n"
            "        ord_i = sorted(range(n), key=lambda i: v[i])\n"
            "        out, i = [0.0] * n, 0\n"
            "        while i < n:\n"
            "            j = i\n"
            "            while j + 1 < n and v[ord_i[j + 1]] == v[ord_i[i]]:\n"
            "                j += 1\n"
            "            m = 0.5 * (i + j) + 1.0\n"
            "            for k in range(i, j + 1):\n"
            "                out[ord_i[k]] = m\n"
            "            i = j + 1\n"
            "        return out\n"
            "    rx, ry = _rk(x), _rk(y)\n"
            "    mx, my = sum(rx) / n, sum(ry) / n\n"
            "    vx = sum((a - mx) ** 2 for a in rx)\n"
            "    vy = sum((b - my) ** 2 for b in ry)\n"
            "    return 0.0 if vx <= 1e-12 or vy <= 1e-12 else sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(vx * vy)\n"
        ),
        (
            "import math\n"
            "def spearman_corr(x: list[float], y: list[float]) -> float:\n"
            "    n = len(x)\n"
            "    if n < 3:\n"
            "        return 0.0\n"
            "    def _rk(v):\n"
            "        ord_i = sorted(range(n), key=lambda i: v[i])\n"
            "        out, i = [0.0] * n, 0\n"
            "        while i < n:\n"
            "            j = i\n"
            "            while j + 1 < n and v[ord_i[j + 1]] == v[ord_i[i]]:\n"
            "                j += 1\n"
            "            m = float(i + 1)\n"
            "            for k in range(i, j + 1):\n"
            "                out[ord_i[k]] = m\n"
            "            i = j + 1\n"
            "        return out\n"
            "    rx, ry = _rk(x), _rk(y)\n"
            "    mx, my = sum(rx) / n, sum(ry) / n\n"
            "    vx = sum((a - mx) ** 2 for a in rx)\n"
            "    vy = sum((b - my) ** 2 for b in ry)\n"
            "    return 0.0 if vx <= 1e-12 or vy <= 1e-12 else sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(vx * vy)\n"
        ),
        (
            "assert abs(spearman_corr([1, 2, 100, 1000], [1, 2, 3, 4]) - 1.0) < 1e-9\n"
            "assert spearman_corr([1, 1, 1], [1, 2, 3]) == 0.0\n"
            "r = spearman_corr([1, 2, 2, 4], [2, 1, 3, 4])\n"
            "assert abs(r - 3.0 / (22.5 ** 0.5)) < 1e-9\n"
        ),
        source_loop="Loop 5/9",
        source_ref="sim/singlecell_crc_icb_compartments.py::spearman_r",
        critique="Uses min-rank instead of midrank inside Spearman correlation, breaking tied observations.",
    ),
    _b(
        "biob2_val_harrell_c_index",
        "validation",
        "survival_analysis",
        "Exact Harrell's C-index for right-censored survival",
        "harrell_c_index(risk: list[float], times: list[float], events: list[int]) -> float",
        "over comparable pairs (t_i < t_j and e_i == 1), score 1.0 if risk_i > risk_j and 0.5 on ties.",
        (
            "def harrell_c_index(risk: list[float], times: list[float], events: list[int]) -> float:\n"
            "    n = len(risk)\n"
            "    conc = comp = 0.0\n"
            "    for i in range(n):\n"
            "        if events[i] != 1:\n"
            "            continue\n"
            "        for j in range(n):\n"
            "            if times[i] < times[j]:\n"
            "                comp += 1.0\n"
            "                conc += 1.0 if risk[i] > risk[j] else (0.5 if risk[i] == risk[j] else 0.0)\n"
            "    return float('nan') if comp == 0.0 else conc / comp\n"
        ),
        (
            "def harrell_c_index(risk: list[float], times: list[float], events: list[int]) -> float:\n"
            "    n = len(risk)\n"
            "    conc = comp = 0.0\n"
            "    for i in range(n):\n"
            "        for j in range(n):\n"
            "            if times[i] < times[j]:\n"
            "                comp += 1.0\n"
            "                conc += 1.0 if risk[i] > risk[j] else (0.5 if risk[i] == risk[j] else 0.0)\n"
            "    return float('nan') if comp == 0.0 else conc / comp\n"
        ),
        (
            "c = harrell_c_index([0.1, 0.9, 0.2], [1.0, 2.0, 5.0], [0, 1, 0])\n"
            "assert abs(c - 1.0) < 1e-9\n"
            "c2 = harrell_c_index([0.5, 0.5], [1.0, 2.0], [1, 1])\n"
            "assert abs(c2 - 0.5) < 1e-9\n"
        ),
        source_loop="Loop 6/10",
        source_ref="sim/pmmr_crc_rfs_prognostic.py::harrell_c_index",
        critique="Ignores censoring indicator (events[i] != 1), counting censored earlier times as events.",
    ),
    # ======================== TEST_EXT SPLIT (12 strictly held-out tasks — B2 >= 8 gate) ========================
    _b(
        "biob2_test_breslow_partial_ll",
        "test_ext",
        "survival_analysis",
        "Exact Breslow Cox partial log-likelihood",
        "breslow_partial_ll(eta: list[float], times: list[float], events: list[int]) -> float",
        "sum eta_i - log(sum_{j: t_j >= t_i} exp(eta_j)) over all i with events[i] == 1.",
        (
            "import math\n"
            "def breslow_partial_ll(eta: list[float], times: list[float], events: list[int]) -> float:\n"
            "    ws = [math.exp(e) for e in eta]\n"
            "    ll = 0.0\n"
            "    for i, ev in enumerate(events):\n"
            "        if ev == 1:\n"
            "            s0 = sum(ws[j] for j in range(len(times)) if times[j] >= times[i])\n"
            "            ll += eta[i] - math.log(s0)\n"
            "    return ll\n"
        ),
        (
            "import math\n"
            "def breslow_partial_ll(eta: list[float], times: list[float], events: list[int]) -> float:\n"
            "    ws = [math.exp(e) for e in eta]\n"
            "    ll = 0.0\n"
            "    for i, ev in enumerate(events):\n"
            "        if ev == 1:\n"
            "            s0 = sum(ws[j] for j in range(len(times)) if times[j] > times[i] or j == i)\n"
            "            ll += eta[i] - math.log(s0)\n"
            "    return ll\n"
        ),
        (
            "import math\n"
            "ll = breslow_partial_ll([0.0, 0.0, 0.0], [2.0, 2.0, 5.0], [1, 1, 0])\n"
            "assert abs(ll - (-2.0 * math.log(3.0))) < 1e-9\n"
        ),
        source_loop="Loop 6/8/10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::fit_cox_breslow",
        critique="Drops tied simultaneous events (times[j] == times[i]) from the Breslow risk set.",
    ),
    _b(
        "biob2_test_breslow_baseline_hazard",
        "test_ext",
        "survival_analysis",
        "Breslow cumulative baseline hazard Lambda0(t_eval)",
        "breslow_cum_hazard(t_eval: float, eta: list[float], times: list[float], events: list[int]) -> float",
        "sum d_u / sum_{j: t_j >= u} exp(eta_j) over unique event times u <= t_eval.",
        (
            "import math\n"
            "def breslow_cum_hazard(t_eval: float, eta: list[float], times: list[float], events: list[int]) -> float:\n"
            "    ws = [math.exp(e) for e in eta]\n"
            "    u_times = sorted({t for t, ev in zip(times, events) if ev == 1 and t <= t_eval})\n"
            "    h0 = 0.0\n"
            "    for u in u_times:\n"
            "        d_u = sum(1 for t, ev in zip(times, events) if ev == 1 and t == u)\n"
            "        s0 = sum(w for t, w in zip(times, ws) if t >= u)\n"
            "        h0 += d_u / s0\n"
            "    return h0\n"
        ),
        (
            "import math\n"
            "def breslow_cum_hazard(t_eval: float, eta: list[float], times: list[float], events: list[int]) -> float:\n"
            "    ws = [math.exp(e) for e in eta]\n"
            "    u_times = sorted({t for t, ev in zip(times, events) if ev == 1 and t < t_eval})\n"
            "    h0 = 0.0\n"
            "    for u in u_times:\n"
            "        d_u = sum(1 for t, ev in zip(times, events) if ev == 1 and t == u)\n"
            "        s0 = sum(w for t, w in zip(times, ws) if t >= u)\n"
            "        h0 += d_u / s0\n"
            "    return h0\n"
        ),
        (
            "h = breslow_cum_hazard(2.0, [0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [1, 1, 0])\n"
            "assert abs(h - (1.0 / 3.0 + 1.0 / 2.0)) < 1e-9\n"
        ),
        source_loop="Loop 6/10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::fit_cox_breslow",
        critique="Uses strict u < t_eval, missing the baseline hazard jump exactly at t_eval.",
    ),
    _b(
        "biob2_test_cox_score_null_stat",
        "test_ext",
        "survival_analysis",
        "Null Breslow Cox Rao score (U, I, z) at beta=0",
        "cox_null_score_uvz(x: list[float], times: list[float], events: list[int]) -> tuple[float, float, float]",
        "at beta=0, return (U, I, z = U / sqrt(I)) summing over events i with risk set {j: t_j >= t_i}.",
        (
            "import math\n"
            "def cox_null_score_uvz(x: list[float], times: list[float], events: list[int]) -> tuple[float, float, float]:\n"
            "    u_tot = info = 0.0\n"
            "    for i, ev in enumerate(events):\n"
            "        if ev != 1:\n"
            "            continue\n"
            "        rs = [x[j] for j in range(len(x)) if times[j] >= times[i]]\n"
            "        mu = sum(rs) / len(rs)\n"
            "        u_tot += x[i] - mu\n"
            "        info += sum((v - mu) ** 2 for v in rs) / len(rs)\n"
            "    z = u_tot / math.sqrt(info) if info > 1e-12 else 0.0\n"
            "    return u_tot, info, z\n"
        ),
        (
            "import math\n"
            "def cox_null_score_uvz(x: list[float], times: list[float], events: list[int]) -> tuple[float, float, float]:\n"
            "    u_tot = info = 0.0\n"
            "    for i, ev in enumerate(events):\n"
            "        if ev != 1:\n"
            "            continue\n"
            "        rs = [x[j] for j in range(len(x)) if times[j] >= times[i]]\n"
            "        mu = sum(rs) / len(rs)\n"
            "        u_tot += x[i] - mu\n"
            "        info += sum((v - mu) ** 2 for v in rs) / len(rs)\n"
            "    z = u_tot / info if info > 1e-12 else 0.0\n"
            "    return u_tot, info, z\n"
        ),
        (
            "import math\n"
            "u, info, z = cox_null_score_uvz([1.0, 0.0, 0.0], [1.0, 2.0, 3.0], [1, 0, 0])\n"
            "assert abs(u - 2.0 / 3.0) < 1e-9 and abs(info - 2.0 / 9.0) < 1e-9\n"
            "assert abs(z - math.sqrt(2.0)) < 1e-9\n"
        ),
        source_loop="Loop 10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::cox_score_uv_batch",
        critique="Divides Rao score U by information I (one-step beta) instead of sqrt(I) (z-statistic).",
    ),
    _b(
        "biob2_test_stratified_score_pool",
        "test_ext",
        "meta_analysis",
        "Exact stratified multi-cohort Rao score Z pooling",
        "stratified_score_z(uv_pairs: list[tuple[float, float]]) -> float",
        "return sum(U_k) / sqrt(sum(V_k)), or 0.0 if sum(V_k) <= 1e-12.",
        (
            "import math\n"
            "def stratified_score_z(uv_pairs: list[tuple[float, float]]) -> float:\n"
            "    tot_u = sum(u for u, _ in uv_pairs)\n"
            "    tot_v = sum(v for _, v in uv_pairs)\n"
            "    return tot_u / math.sqrt(tot_v) if tot_v > 1e-12 else 0.0\n"
        ),
        (
            "import math\n"
            "def stratified_score_z(uv_pairs: list[tuple[float, float]]) -> float:\n"
            "    zs = [u / math.sqrt(v) for u, v in uv_pairs if v > 1e-12]\n"
            "    return sum(zs) / len(zs) if zs else 0.0\n"
        ),
        (
            "assert abs(stratified_score_z([(-2.0, 4.0), (-2.0, 4.0), (-4.0, 8.0)]) - (-2.0)) < 1e-9\n"
            "assert stratified_score_z([(0.0, 0.0)]) == 0.0\n"
        ),
        source_loop="Loop 10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::evaluate_pooled_panel",
        critique="Takes mean of individual z_k instead of sum(U_k)/sqrt(sum(V_k)), throwing away pooled power.",
    ),
    _b(
        "biob2_test_dersimonian_laird_re",
        "test_ext",
        "meta_analysis",
        "DerSimonian-Laird random-effects meta-analysis (beta_re, se_re, tau2)",
        "meta_random_effects_dl(betas: list[float], ses: list[float]) -> tuple[float, float, float]",
        "compute tau2 = max(0, (Q - (k-1)) / (sw - sum(w^2)/sw)) and w*_i = 1 / (se_i**2 + tau2).",
        (
            "import math\n"
            "def meta_random_effects_dl(betas: list[float], ses: list[float]) -> tuple[float, float, float]:\n"
            "    k = len(betas)\n"
            "    ws = [1.0 / (s * s) for s in ses]\n"
            "    sw = sum(ws)\n"
            "    b_fe = sum(w * b for w, b in zip(ws, betas)) / sw\n"
            "    q = sum(w * (b - b_fe) ** 2 for w, b in zip(ws, betas))\n"
            "    c = sw - sum(w * w for w in ws) / sw\n"
            "    tau2 = max(0.0, (q - (k - 1)) / c) if (k > 1 and c > 1e-12) else 0.0\n"
            "    wr = [1.0 / (s * s + tau2) for s in ses]\n"
            "    swr = sum(wr)\n"
            "    return sum(w * b for w, b in zip(wr, betas)) / swr, math.sqrt(1.0 / swr), tau2\n"
        ),
        (
            "import math\n"
            "def meta_random_effects_dl(betas: list[float], ses: list[float]) -> tuple[float, float, float]:\n"
            "    k = len(betas)\n"
            "    ws = [1.0 / (s * s) for s in ses]\n"
            "    sw = sum(ws)\n"
            "    b_fe = sum(w * b for w, b in zip(ws, betas)) / sw\n"
            "    q = sum(w * (b - b_fe) ** 2 for w, b in zip(ws, betas))\n"
            "    c = sw - sum(w * w for w in ws) / sw\n"
            "    tau2 = max(0.0, (q - (k - 1)) / c) if (k > 1 and c > 1e-12) else 0.0\n"
            "    wr = [1.0 / ((s + tau2) ** 2) for s in ses]\n"
            "    swr = sum(wr)\n"
            "    return sum(w * b for w, b in zip(wr, betas)) / swr, math.sqrt(1.0 / swr), tau2\n"
        ),
        (
            "b, se, t2 = meta_random_effects_dl([-0.5, 0.0, 0.5], [0.1, 0.1, 0.1])\n"
            "assert abs(b) < 1e-9 and abs(t2 - 0.24) < 1e-9\n"
            "assert abs(se - (0.25 / 3.0) ** 0.5) < 1e-9\n"
        ),
        source_loop="Loop 10",
        source_ref="sim/clinical_pooled_crc_pancancer.py::meta_analyze_log_hr",
        critique="Adds tau2 to SE before squaring ((se+tau2)**2) instead of variance scale (se**2 + tau2).",
    ),
    _b(
        "biob2_test_ols_residualize",
        "test_ext",
        "confounder_control",
        "OLS residualize y on single covariate x (with intercept)",
        "ols_residualize(y: list[float], x: list[float]) -> list[float]",
        "return y_i - (a + b * x_i); if x has zero variance return y_i - mean(y).",
        (
            "def ols_residualize(y: list[float], x: list[float]) -> list[float]:\n"
            "    n = len(y)\n"
            "    my, mx = sum(y) / n, sum(x) / n\n"
            "    sxx = sum((xi - mx) ** 2 for xi in x)\n"
            "    if sxx <= 1e-12:\n"
            "        return [yi - my for yi in y]\n"
            "    slope = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / sxx\n"
            "    intercept = my - slope * mx\n"
            "    return [yi - (intercept + slope * xi) for xi, yi in zip(x, y)]\n"
        ),
        (
            "def ols_residualize(y: list[float], x: list[float]) -> list[float]:\n"
            "    n = len(y)\n"
            "    my, mx = sum(y) / n, sum(x) / n\n"
            "    sxx = sum((xi - mx) ** 2 for xi in x)\n"
            "    if sxx <= 1e-12:\n"
            "        return [yi - my for yi in y]\n"
            "    slope = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / sxx\n"
            "    return [yi - slope * xi for xi, yi in zip(x, y)]\n"
        ),
        (
            "res = ols_residualize([3.0, 5.0, 7.0], [0.0, 1.0, 2.0])\n"
            "assert all(abs(r) < 1e-9 for r in res)\n"
            "assert ols_residualize([2.0, 4.0], [1.0, 1.0]) == [-1.0, 1.0]\n"
        ),
        source_loop="Loop 7",
        source_ref="sim/crc_rnaseq_crossplatform_stroma.py",
        critique="Omits the OLS intercept term, leaving a nonzero constant offset in residuals.",
    ),
    _b(
        "biob2_test_deseq2_size_factors",
        "test_ext",
        "expression_norm",
        "DESeq2 median-of-ratios size factors",
        "deseq2_size_factors(matrix: list[list[float]]) -> list[float]",
        "using only gene rows where all sample counts > 0, compute per-sample median(c_ij / geomean(row_i)).",
        (
            "import math, statistics\n"
            "def deseq2_size_factors(matrix: list[list[float]]) -> list[float]:\n"
            "    m = len(matrix[0])\n"
            "    pos_rows = [r for r in matrix if all(v > 0.0 for v in r)]\n"
            "    ratios = [[] for _ in range(m)]\n"
            "    for r in pos_rows:\n"
            "        gm = math.exp(sum(math.log(v) for v in r) / m)\n"
            "        for j, v in enumerate(r):\n"
            "            ratios[j].append(v / gm)\n"
            "    return [statistics.median(col) for col in ratios]\n"
        ),
        (
            "import math, statistics\n"
            "def deseq2_size_factors(matrix: list[list[float]]) -> list[float]:\n"
            "    m = len(matrix[0])\n"
            "    pos_rows = [r for r in matrix if all(v > 0.0 for v in r)]\n"
            "    ratios = [[] for _ in range(m)]\n"
            "    for r in pos_rows:\n"
            "        am = sum(r) / m\n"
            "        for j, v in enumerate(r):\n"
            "            ratios[j].append(v / am)\n"
            "    return [statistics.median(col) for col in ratios]\n"
        ),
        (
            "mat = [[10, 40], [20, 80], [0, 50]]\n"
            "sf = deseq2_size_factors(mat)\n"
            "assert abs(sf[0] - 0.5) < 1e-9 and abs(sf[1] - 2.0) < 1e-9\n"
        ),
        source_loop="Loop 4",
        source_ref="sim/mmrd_mhci_cicb_crc_replay.py",
        critique="Uses arithmetic row mean instead of geometric mean for the pseudo-reference sample.",
    ),
    _b(
        "biob2_test_l2_logistic_logloss",
        "test_ext",
        "transfer_models",
        "L2-regularized binary logistic loss (unpenalized bias)",
        "l2_logistic_loss(X: list[list[float]], y: list[int], w: list[float], b: float, lam: float) -> float",
        "return mean binary cross-entropy + 0.5 * lam * sum(wj^2) / n (do not penalize bias b).",
        (
            "import math\n"
            "def l2_logistic_loss(X: list[list[float]], y: list[int], w: list[float], b: float, lam: float) -> float:\n"
            "    n = len(y)\n"
            "    ce = 0.0\n"
            "    for row, yi in zip(X, y):\n"
            "        z = max(-30.0, min(30.0, sum(a * c for a, c in zip(row, w)) + b))\n"
            "        p = 1.0 / (1.0 + math.exp(-z))\n"
            "        ce -= yi * math.log(max(1e-12, p)) + (1 - yi) * math.log(max(1e-12, 1.0 - p))\n"
            "    return ce / n + 0.5 * lam * sum(wj * wj for wj in w) / n\n"
        ),
        (
            "import math\n"
            "def l2_logistic_loss(X: list[list[float]], y: list[int], w: list[float], b: float, lam: float) -> float:\n"
            "    n = len(y)\n"
            "    ce = 0.0\n"
            "    for row, yi in zip(X, y):\n"
            "        z = max(-30.0, min(30.0, sum(a * c for a, c in zip(row, w)) + b))\n"
            "        p = 1.0 / (1.0 + math.exp(-z))\n"
            "        ce -= yi * math.log(max(1e-12, p)) + (1 - yi) * math.log(max(1e-12, 1.0 - p))\n"
            "    return ce / n + 0.5 * lam * (sum(wj * wj for wj in w) + b * b) / n\n"
        ),
        (
            "import math\n"
            "loss = l2_logistic_loss([[0.0], [0.0]], [0, 1], [2.0], 4.0, 1.0)\n"
            "p = 1.0 / (1.0 + math.exp(-4.0))\n"
            "exp = 0.5 * (-math.log(1 - p) - math.log(p)) + 0.5 * 4.0 / 2.0\n"
            "assert abs(loss - exp) < 1e-9\n"
        ),
        source_loop="Loop 5/7",
        source_ref="sim/cross_cohort_crc_wnt_cyt.py",
        critique="Incorrectly applies the L2 penalty to the intercept b as well as weights w.",
    ),
    _b(
        "biob2_test_d_brd9_differential",
        "test_ext",
        "biomarker_axis",
        "BRD9 differential correlation D = rho(BRD9, CDK4) - rho(BRD9, CDKN1B)",
        "d_brd9_contrast(brd9: list[float], cdk4: list[float], cdkn1b: list[float]) -> float",
        "return Pearson-on-midranks rho(brd9, cdk4) - rho(brd9, cdkn1b) (each rho 0.0 if constant).",
        (
            "import math\n"
            "def d_brd9_contrast(brd9: list[float], cdk4: list[float], cdkn1b: list[float]) -> float:\n"
            "    def _sp(a, b):\n"
            "        n = len(a)\n"
            "        ma, mb = sum(a) / n, sum(b) / n\n"
            "        va = sum((x - ma) ** 2 for x in a)\n"
            "        vb = sum((y - mb) ** 2 for y in b)\n"
            "        return 0.0 if va <= 1e-12 or vb <= 1e-12 else sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)\n"
            "    def _rk(v):\n"
            "        return [sum(1 for u in v if u < x) + 0.5 * (sum(1 for u in v if u == x) + 1) for x in v]\n"
            "    return _sp(_rk(brd9), _rk(cdk4)) - _sp(_rk(brd9), _rk(cdkn1b))\n"
        ),
        (
            "import math\n"
            "def d_brd9_contrast(brd9: list[float], cdk4: list[float], cdkn1b: list[float]) -> float:\n"
            "    def _sp(a, b):\n"
            "        n = len(a)\n"
            "        ma, mb = sum(a) / n, sum(b) / n\n"
            "        va = sum((x - ma) ** 2 for x in a)\n"
            "        vb = sum((y - mb) ** 2 for y in b)\n"
            "        return 0.0 if va <= 1e-12 or vb <= 1e-12 else sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)\n"
            "    def _rk(v):\n"
            "        return [sum(1 for u in v if u < x) + 0.5 * (sum(1 for u in v if u == x) + 1) for x in v]\n"
            "    return _sp(_rk(brd9), _rk(cdk4)) + _sp(_rk(brd9), _rk(cdkn1b))\n"
        ),
        (
            "assert abs(d_brd9_contrast([1, 2, 3, 4], [2, 4, 6, 8], [9, 7, 5, 1]) - 2.0) < 1e-9\n"
            "assert abs(d_brd9_contrast([1, 2, 3, 4], [4, 3, 2, 1], [4, 4, 4, 4]) - (-1.0)) < 1e-9\n"
        ),
        source_loop="Loop 1/5/9",
        source_ref="sim/singlecell_crc_icb_compartments.py::_d_brd9_stats",
        critique="Adds rho(BRD9, CDKN1B) instead of subtracting the repressed target, yielding 0.0 instead of 2.0.",
    ),
    _b(
        "biob2_test_s_cross_composite",
        "test_ext",
        "biomarker_axis",
        "Training-free cross-cohort S_cross = z(CYT_8) - z(WNT_9)",
        "s_cross_score(cyt_vals: list[float], wnt_vals: list[float]) -> list[float]",
        "standardize cyt_vals and wnt_vals separately (ddof=1, 0.0 if constant) and return z_cyt - z_wnt.",
        (
            "import math\n"
            "def s_cross_score(cyt_vals: list[float], wnt_vals: list[float]) -> list[float]:\n"
            "    def _z(v):\n"
            "        n = len(v)\n"
            "        mu = sum(v) / n\n"
            "        sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (n - 1)) if n > 1 else 0.0\n"
            "        return [0.0] * n if sd <= 1e-12 else [(x - mu) / sd for x in v]\n"
            "    return [c - w for c, w in zip(_z(cyt_vals), _z(wnt_vals))]\n"
        ),
        (
            "import math\n"
            "def s_cross_score(cyt_vals: list[float], wnt_vals: list[float]) -> list[float]:\n"
            "    def _z(v):\n"
            "        n = len(v)\n"
            "        mu = sum(v) / n\n"
            "        sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (n - 1)) if n > 1 else 0.0\n"
            "        return [0.0] * n if sd <= 1e-12 else [(x - mu) / sd for x in v]\n"
            "    return [w - c for c, w in zip(_z(cyt_vals), _z(wnt_vals))]\n"
        ),
        (
            "sc = s_cross_score([10.0, 2.0, 6.0], [1.0, 9.0, 5.0])\n"
            "assert abs(sc[0] - 2.0) < 1e-9 and abs(sc[1] + 2.0) < 1e-9 and abs(sc[2]) < 1e-9\n"
        ),
        source_loop="Loop 5/7",
        source_ref="sim/cross_cohort_crc_wnt_cyt.py",
        critique="Inverts the composite sign to z(WNT_9) - z(CYT_8), flipping dMMR/MSI discrimination.",
    ),
    _b(
        "biob2_test_haldane_log_odds",
        "test_ext",
        "clinical_stats",
        "Haldane-Anscombe corrected 2x2 log-odds ratio and SE",
        "haldane_log_odds(a: int, b: int, c: int, d: int) -> tuple[float, float]",
        "add 0.5 to all four 2x2 cells and return (log((a*d)/(b*c)), sqrt(1/a + 1/b + 1/c + 1/d)).",
        (
            "import math\n"
            "def haldane_log_odds(a: int, b: int, c: int, d: int) -> tuple[float, float]:\n"
            "    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5\n"
            "    lor = math.log((aa * dd) / (bb * cc))\n"
            "    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)\n"
            "    return lor, se\n"
        ),
        (
            "import math\n"
            "def haldane_log_odds(a: int, b: int, c: int, d: int) -> tuple[float, float]:\n"
            "    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5\n"
            "    lor = math.log((aa * cc) / (bb * dd))\n"
            "    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)\n"
            "    return lor, se\n"
        ),
        (
            "import math\n"
            "lor, se = haldane_log_odds(10, 0, 1, 9)\n"
            "assert abs(lor - math.log((10.5 * 9.5) / (0.5 * 1.5))) < 1e-9\n"
            "assert abs(se - math.sqrt(1 / 10.5 + 1 / 0.5 + 1 / 1.5 + 1 / 9.5)) < 1e-9\n"
        ),
        source_loop="Loop 8",
        source_ref="sim/icb_treated_b2m_cd40_response.py",
        critique="Uses column product (a*c)/(b*d) instead of cross-product (a*d)/(b*c).",
    ),
    _b(
        "biob2_test_char_ngram_jaccard",
        "test_ext",
        "dedup_hygiene",
        "Whitespace-normalized character k-gram Jaccard similarity",
        "char_ngram_jaccard(text_a: str, text_b: str, k: int = 5) -> float",
        "collapse whitespace to single spaces, build k-gram sets, and return |A & B| / |A | B|.",
        (
            "import re\n"
            "def char_ngram_jaccard(text_a: str, text_b: str, k: int = 5) -> float:\n"
            "    def _sh(s):\n"
            "        c = re.sub(r'\\s+', ' ', s).strip()\n"
            "        return {c[i : i + k] for i in range(max(1, len(c) - k + 1))}\n"
            "    sa, sb = _sh(text_a), _sh(text_b)\n"
            "    return len(sa & sb) / max(1, len(sa | sb))\n"
        ),
        (
            "import re\n"
            "def char_ngram_jaccard(text_a: str, text_b: str, k: int = 5) -> float:\n"
            "    def _sh(s):\n"
            "        c = re.sub(r'\\s+', ' ', s).strip()\n"
            "        return {c[i : i + k] for i in range(max(1, len(c) - k + 1))}\n"
            "    sa, sb = _sh(text_a), _sh(text_b)\n"
            "    return len(sa & sb) / max(1, min(len(sa), len(sb)))\n"
        ),
        (
            "assert abs(char_ngram_jaccard('abcdef', 'abcdef', 3) - 1.0) < 1e-9\n"
            "assert abs(char_ngram_jaccard('abcdef', 'abcdefg', 5) - 2.0 / 3.0) < 1e-9\n"
        ),
        source_loop="Loop 8-10",
        source_ref="scripts/build_jepa_x2_oracle_candidates.py::jaccard",
        critique="Divides by min(|A|, |B|) (Szymkiewicz-Simpson overlap) instead of union |A | B|.",
    ),
)

_SINGLE_EDIT_MUTANTS: tuple[tuple[str, str], ...] = (
    (">=", ">"),
    ("<=", "<"),
    (" + ", " - "),
    (" - ", " + "),
    ("==", "!="),
    (" and ", " or "),
    ("True", "False"),
    ("1e-12", "1e2"),
)


def _norm_code(code: str) -> str:
    no_comments = re.sub(r"#.*", "", code or "")
    no_doc = re.sub(r'"""[\s\S]*?"""', "", no_comments)
    return re.sub(r"\s+", " ", no_doc).strip()


def _difflib_sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _norm_code(a), _norm_code(b)).ratio()


def _char_5gram_jaccard(a: str, b: str, k: int = 5) -> float:
    def _sh(s: str) -> set[str]:
        c = re.sub(r"\s+", " ", s or "").strip()
        return {c[i : i + k] for i in range(max(1, len(c) - k + 1))}

    sa, sb = _sh(a), _sh(b)
    return len(sa & sb) / max(1, len(sa | sb))


def _auroc_mw(scores: Sequence[float], labels: Sequence[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > q else (0.5 if p == q else 0.0) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def _extract_fn_names(code: str) -> set[str]:
    tree = ast.parse(code)
    return {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


def _is_trivial_stub(code: str) -> bool:
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and len(node.body) == 1:
            stmt = node.body[0]
            if isinstance(stmt, ast.Pass):
                return True
            if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Constant) and stmt.value.value in (None, 0, 0.0, False, True):
                return True
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis:
                return True
    return False


def run_task_isolated(code: str, harness: str, *, timeout_s: float = 10.0) -> bool:
    """Execute candidate code + deterministic test harness in an isolated `python -I` subprocess."""
    with tempfile.TemporaryDirectory(prefix="biolm_b2_") as td:
        p = Path(td) / "check.py"
        p.write_text(code + "\n" + harness + "\n", encoding="utf-8")
        try:
            res = subprocess.run([sys.executable, "-I", str(p)], capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return False
        return res.returncode == 0


def _py_reformat(code: str) -> str:
    return ast.unparse(ast.parse(code)) + "\n"


def _py_rename_locals(code: str, suffix: str = "_v2") -> str:
    tree = ast.parse(code)
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        params = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
        if fn.args.vararg:
            params.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            params.add(fn.args.kwarg.arg)
        stores = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} - params
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and n.id in stores and not n.id.startswith("_"):
                n.id += suffix
    return ast.unparse(tree) + "\n"


def build_b2_payload() -> dict[str, Any]:
    """Build exact `hivemind.jepa_x.biolm_b2_tasks.v1` JSON payload passing Amendment B2 gate."""
    hist_tests = [t for t in BIO_BENCHMARK_TASKS if t.split == "test"]
    task_dicts: list[dict[str, Any]] = []
    for t in BIO_B2_TASKS:
        dup = max([_difflib_sim(t.prompt, h.prompt) for h in hist_tests] + [_difflib_sim(t.reference_code, h.reference_code) for h in hist_tests])
        meta = BIO_B2_TASK_META[t.task_id]
        task_dicts.append(
            {
                "task_id": t.task_id,
                "split": t.split,
                "category": t.category,
                "title": t.title,
                "prompt": t.prompt,
                "reference_code": t.reference_code,
                "wrong_code": t.wrong_code,
                "test_harness": t.test_harness,
                "max_similarity_to_historical_tests": round(dup, 4),
                "n_cases": max(1, t.test_harness.count("assert ")),
                "source_loop": meta["source_loop"],
                "source_ref": meta["source_ref"],
                "critique": meta["critique"],
            }
        )
    counts = {s: sum(1 for d in task_dicts if d["split"] == s) for s in ("train", "validation", "test_ext")}
    tasks_sha = hashlib.sha256(json.dumps(task_dicts, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "schema": "hivemind.jepa_x.biolm_b2_tasks.v1",
        "rule": "amendment B2 (>=12 validation, >=8 test_ext, post-d3e0aeb Oncology Loops 1-10)",
        "source_repo": "xaviercallens/SocrateAI-Scientific-Oncology-Epigenetics",
        "contamination_cutoff_commit": ONCOLOGY_CONTAMINATION_COMMIT,
        "counts": counts,
        "min_val_tasks_required": 12,
        "min_ext_tasks_required": 8,
        "b2_gate_passed": counts["validation"] >= 12 and counts["test_ext"] >= 8,
        "tasks_sha256": tasks_sha,
        "tasks": task_dicts,
    }


def build_oracle_candidates(*, splits: Sequence[str] = ("validation", "test_ext"), include_variants: bool = True) -> list[dict[str, Any]]:
    """Build real-oracle-labelled candidate JSONL rows compatible with PR #1177/#1180/#1182."""
    hist_tests = [t for t in BIO_BENCHMARK_TASKS if t.split == "test"]
    split_set = set(splits)
    rows: list[dict[str, Any]] = []
    for t in BIO_B2_TASKS:
        if t.split not in split_set:
            continue
        cands: list[tuple[str, str]] = [("ref", t.reference_code), ("wrong_semantic", t.wrong_code)]
        if include_variants:
            for tag, fn in (("ref_unparse", _py_reformat), ("ref_rename", _py_rename_locals)):
                try:
                    v = fn(t.reference_code)
                    if v not in {c for _, c in cands}:
                        cands.append((tag, v))
                except SyntaxError:
                    pass
            m_count = 0
            for old, new in _SINGLE_EDIT_MUTANTS:
                if old in t.reference_code:
                    mut = t.reference_code.replace(old, new, 1)
                    if mut not in {c for _, c in cands}:
                        try:
                            ast.parse(mut)
                        except SyntaxError:
                            continue
                        cands.append((f"mut_{m_count}", mut))
                        m_count += 1
                        if m_count >= 2:
                            break
        for tag, code in cands:
            if max(_char_5gram_jaccard(code, h.reference_code) for h in hist_tests) >= DEDUP_THRESHOLD:
                continue
            passed = run_task_isolated(code, t.test_harness)
            rows.append(
                {
                    "id": f"{t.task_id}__{tag}",
                    "label": 1 if passed else 0,
                    "prompt": t.prompt,
                    "code": code,
                    "family": t.category,
                    "cluster": t.task_id,
                    "split": t.split,
                    "source": BIO_B2_TASK_META[t.task_id]["source_ref"],
                    "oracle_variant": tag,
                }
            )
    return rows


def verify_bank() -> dict[str, Any]:
    """Run full oracle, dedup, contamination, stub, and length-deconfounding verification."""
    hist_tests = [t for t in BIO_BENCHMARK_TASKS if t.split == "test"]
    ref_pass = 0
    wrong_rej = 0
    stubs: list[str] = []
    contaminated: list[str] = []
    max_hist_diff = 0.0
    max_hist_jacc = 0.0
    failures: list[str] = []

    char_scores, line_scores, tok_scores, labels = [], [], [], []
    for t in BIO_B2_TASKS:
        fn_names = _extract_fn_names(t.reference_code)
        overlap = fn_names & CONTAMINATED_FUNCTIONS_D3E0AEB
        if overlap:
            contaminated.append(f"{t.task_id}:{sorted(overlap)}")
        if _is_trivial_stub(t.reference_code) or _is_trivial_stub(t.wrong_code):
            stubs.append(t.task_id)
        for h in hist_tests:
            max_hist_diff = max(max_hist_diff, _difflib_sim(t.prompt, h.prompt), _difflib_sim(t.reference_code, h.reference_code))
            max_hist_jacc = max(max_hist_jacc, _char_5gram_jaccard(t.reference_code, h.reference_code))
        ok_ref = run_task_isolated(t.reference_code, t.test_harness)
        ok_wrong = run_task_isolated(t.wrong_code, t.test_harness)
        if ok_ref:
            ref_pass += 1
        else:
            failures.append(f"REF_FAIL:{t.task_id}")
        if not ok_wrong:
            wrong_rej += 1
        else:
            failures.append(f"WRONG_PASSED:{t.task_id}")
        for lbl, code in ((1, t.reference_code), (0, t.wrong_code)):
            labels.append(lbl)
            char_scores.append(float(len(code)))
            line_scores.append(float(len(code.splitlines())))
            tok_scores.append(float(len(re.findall(r"\w+|[^\w\s]", code))))

    # Cross-split dedup check (train vs validation/test_ext)
    train_tasks = [t for t in BIO_B2_TASKS if t.split == "train"]
    held_tasks = [t for t in BIO_B2_TASKS if t.split in ("validation", "test_ext")]
    max_cross_jacc = max(
        (_char_5gram_jaccard(a.reference_code, b.reference_code) for a in train_tasks for b in held_tasks),
        default=0.0,
    )

    len_auroc = {
        "char": round(_auroc_mw(char_scores, labels), 4),
        "line": round(_auroc_mw(line_scores, labels), 4),
        "token": round(_auroc_mw(tok_scores, labels), 4),
    }
    len_ok = all(abs(v - 0.5) <= 0.08 for v in len_auroc.values())
    counts = {s: sum(1 for t in BIO_B2_TASKS if t.split == s) for s in ("train", "validation", "test_ext")}
    all_ok = (
        ref_pass == len(BIO_B2_TASKS)
        and wrong_rej == len(BIO_B2_TASKS)
        and not stubs
        and not contaminated
        and max_hist_diff < DEDUP_THRESHOLD
        and max_hist_jacc < DEDUP_THRESHOLD
        and max_cross_jacc < DEDUP_THRESHOLD
        and len_ok
        and counts["validation"] >= 12
        and counts["test_ext"] >= 8
    )
    return {
        "status": "pass" if all_ok else "fail",
        "total_tasks": len(BIO_B2_TASKS),
        "counts": counts,
        "ref_passed": ref_pass,
        "wrong_rejected": wrong_rej,
        "stub_findings": stubs,
        "contaminated_d3e0aeb": contaminated,
        "max_historical_difflib": round(max_hist_diff, 4),
        "max_historical_5gram_jaccard": round(max_hist_jacc, 4),
        "max_cross_split_5gram_jaccard": round(max_cross_jacc, 4),
        "length_auroc": len_auroc,
        "length_deconfounded_ok": len_ok,
        "failures": failures,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true", help="Verify all 36 tasks, dedup, stubs, and length balance")
    ap.add_argument("--export-b2-json", type=Path, default=None, help="Write hivemind.jepa_x.biolm_b2_tasks.v1 JSON")
    ap.add_argument("--export-candidates-jsonl", type=Path, default=None, help="Write oracle-labelled candidate JSONL")
    ap.add_argument("--splits", default="validation,test_ext", help="Comma-separated splits for candidate JSONL")
    ap.add_argument("--no-variants", action="store_true", help="Emit only (ref, wrong_semantic) per task")
    args = ap.parse_args(argv)

    if args.verify:
        rep = verify_bank()
        print(json.dumps(rep, indent=2))
        if rep["status"] != "pass":
            return 2

    if args.export_b2_json is not None:
        payload = build_b2_payload()
        args.export_b2_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_b2_json.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({"exported_b2_json": str(args.export_b2_json), "counts": payload["counts"], "tasks_sha256": payload["tasks_sha256"]}))

    if args.export_candidates_jsonl is not None:
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
        rows = build_oracle_candidates(splits=splits, include_variants=not args.no_variants)
        args.export_candidates_jsonl.parent.mkdir(parents=True, exist_ok=True)
        args.export_candidates_jsonl.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        n_pos = sum(r["label"] == 1 for r in rows)
        n_neg = sum(r["label"] == 0 for r in rows)
        print(json.dumps({"exported_candidates_jsonl": str(args.export_candidates_jsonl), "total": len(rows), "pos": n_pos, "neg": n_neg, "clusters": len({r['cluster'] for r in rows})}))

    if not args.verify and args.export_b2_json is None and args.export_candidates_jsonl is None:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
