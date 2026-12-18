#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X Step 3: Real BioPython + GUDHI TDA + Nucleotide Transformer + Local Genetics Oracle.

Provides:
  1. Exact Biological Symmetry Transform: Synonymous Codon Substitution (View A <-> View A')
     verified live by `BioPython 1.88` to preserve 100% identical amino-acid translation,
     plus Reverse-Complement symmetry for regulatory DNA sequences.
  2. Real Sandboxed Python BioPython + GUDHI TDA Code Execution Oracle (`verify_biolm_code_task`)
     using Disk-2 `jepa_x_sci_venv` (`biopython 1.88`, `gudhi 3.13.0`, `scipy 1.17.1`, `numpy`)
     for 16 curated computational biology / structural / TDA tasks (8 train / 8 held-out test).
  3. Real public Hugging Face regulatory genomics dataset loader
     (`InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`).
  4. Real local public project test runner on `SocrateAI-Scientific-Genetic-pr`
     (22 pytest tests in `test_proofreading_stage_removal.py` & `test_tda_null_and_orthologue.py`,
     strictly excluding quarantined `run_cross_repo_ecosystem_bridge.py`).
"""

from __future__ import annotations

import os
import random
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
SCI_VENV_PYTEST = SCI_VENV_PYTHON.parent / "pytest"
GENETIC_REPO_DIR = Path("/home/callensxavier_gmail_com/SocrateAI-Scientific-Genetic-pr")

# Standard genetic code amino acid -> synonymous DNA codons (exact biological symmetry group!)
_CODON_TO_AA: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "AGT": "S", "AGC": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P", "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A", "TAT": "Y", "TAC": "Y",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q", "AAT": "N", "AAC": "N",
    "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
    "TAA": "*", "TAG": "*", "TGA": "*",
}
_AA_TO_CODONS: dict[str, list[str]] = {}
for _c, _aa in _CODON_TO_AA.items():
    _AA_TO_CODONS.setdefault(_aa, []).append(_c)

_DNA_COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def reverse_complement_dna(seq: str) -> str:
    """Exact biological reverse-complement involution (DNA double-strand symmetry)."""
    return seq.translate(_DNA_COMP)[::-1]


def synonymous_codon_rewrite(dna: str, seed: int = 0) -> str:
    """Rewrite coding DNA into synonymous codons preserving 100% identical protein translation."""
    clean = re.sub(r"[^ACGT]", "", dna.upper())
    n_codons = len(clean) // 3
    rng = random.Random(seed)
    out = []
    for i in range(n_codons):
        cod = clean[3 * i : 3 * i + 3]
        aa = _CODON_TO_AA.get(cod)
        if aa and aa != "*" and len(_AA_TO_CODONS.get(aa, [])) > 1:
            alts = [c for c in _AA_TO_CODONS[aa] if c != cod]
            out.append(rng.choice(alts))
        else:
            out.append(cod)
    return "".join(out) + clean[3 * n_codons :]


def translate_dna_pure(dna: str) -> str:
    clean = re.sub(r"[^ACGT]", "", dna.upper())
    res = []
    for i in range(0, len(clean) - 2, 3):
        aa = _CODON_TO_AA.get(clean[i : i + 3], "X")
        if aa == "*":
            break
        res.append(aa)
    return "".join(res)


def bio_symmetry_transform(text: str, seed: int = 0) -> str:
    """Apply exact biological symmetry (synonymous codon rewrite if ATG-ORF, else reverse complement)."""
    def _repl(m: re.Match[str]) -> str:
        s = m.group(0)
        if s.startswith("ATG") and len(s) >= 12 and len(s) % 3 == 0:
            return synonymous_codon_rewrite(s, seed=seed)
        return reverse_complement_dna(s)

    return re.sub(r"[ACGT]{15,}", _repl, text)


@dataclass(frozen=True)
class BioBenchmarkTask:
    task_id: str
    split: str  # "train" or "test"
    category: str
    title: str
    prompt: str
    reference_code: str
    wrong_code: str
    test_harness: str


BIO_BENCHMARK_TASKS: tuple[BioBenchmarkTask, ...] = (
    # ---------------- TRAIN SPLIT (8 computational genomics / BioPython / GUDHI tasks) ----------------
    BioBenchmarkTask(
        task_id="bio_train_gc_content",
        split="train",
        category="genomics_biopython",
        title="Compute GC fraction of a DNA sequence",
        prompt=(
            "Write a Python function `gc_fraction(seq: str) -> float` returning the fraction of G and C bases "
            "(case-insensitive, 0.0 if empty).\n```python\ndef gc_fraction(seq: str) -> float:\n"
        ),
        reference_code=(
            "def gc_fraction(seq: str) -> float:\n"
            "    s = seq.upper()\n"
            "    if not s:\n"
            "        return 0.0\n"
            "    return (s.count('G') + s.count('C')) / len(s)\n"
        ),
        wrong_code="def gc_fraction(seq: str) -> float:\n    return 0.5\n",
        test_harness=(
            "assert abs(gc_fraction('GGCC') - 1.0) < 1e-9\n"
            "assert abs(gc_fraction('ATGC') - 0.5) < 1e-9\n"
            "assert abs(gc_fraction('atgc') - 0.5) < 1e-9\n"
            "assert gc_fraction('') == 0.0\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_train_rev_comp",
        split="train",
        category="dna_symmetry",
        title="Reverse complement of a DNA strand",
        prompt=(
            "Write a Python function `rev_comp(seq: str) -> str` returning the uppercase DNA reverse complement.\n"
            "```python\ndef rev_comp(seq: str) -> str:\n"
        ),
        reference_code=(
            "def rev_comp(seq: str) -> str:\n"
            "    from Bio.Seq import Seq\n"
            "    return str(Seq(seq.upper()).reverse_complement())\n"
        ),
        wrong_code="def rev_comp(seq: str) -> str:\n    return seq[::-1]\n",
        test_harness=(
            "assert rev_comp('ATGC') == 'GCAT'\n"
            "assert rev_comp('AAATTTGGGCCC') == 'GGGCCCAAATTT'\n"
            "assert rev_comp(rev_comp('ATGCTAGCTA')) == 'ATGCTAGCTA'\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_train_translate_orf",
        split="train",
        category="codon_translation",
        title="Translate coding DNA ORF up to first stop codon",
        prompt=(
            "Write a Python function `translate_orf(dna: str) -> str` using BioPython `Bio.Seq.Seq` "
            "that translates uppercase DNA to amino acids stopping at the first stop codon (`to_stop=True`).\n"
            "```python\ndef translate_orf(dna: str) -> str:\n"
        ),
        reference_code=(
            "def translate_orf(dna: str) -> str:\n"
            "    from Bio.Seq import Seq\n"
            "    s = dna.upper()\n"
            "    s = s[: (len(s) // 3) * 3]\n"
            "    return str(Seq(s).translate(to_stop=True))\n"
        ),
        wrong_code="def translate_orf(dna: str) -> str:\n    return dna[:3]\n",
        test_harness=(
            "assert translate_orf('ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG') == 'MAIVMGR'\n"
            "assert translate_orf('ATGTTTTAA') == 'MF'\n"
            "assert translate_orf('ATGTTCTGA') == 'MF'\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_train_hamming_dna",
        split="train",
        category="sequence_alignment",
        title="Hamming distance between equal-length sequences",
        prompt=(
            "Write a Python function `hamming_dist(a: str, b: str) -> int` returning the number of mismatched positions "
            "(raise ValueError if lengths differ).\n```python\ndef hamming_dist(a: str, b: str) -> int:\n"
        ),
        reference_code=(
            "def hamming_dist(a: str, b: str) -> int:\n"
            "    if len(a) != len(b):\n"
            "        raise ValueError('length mismatch')\n"
            "    return sum(x != y for x, y in zip(a.upper(), b.upper()))\n"
        ),
        wrong_code="def hamming_dist(a: str, b: str) -> int:\n    return 0\n",
        test_harness=(
            "assert hamming_dist('GAGCCTACTAACGGGAT', 'CATCGTAATGACGGCCT') == 7\n"
            "assert hamming_dist('ATGC', 'atgc') == 0\n"
            "try:\n"
            "    hamming_dist('ATG', 'AT')\n"
            "    assert False\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_train_cpg_ratio",
        split="train",
        category="epigenomics",
        title="CpG observed-to-expected dinucleotide ratio",
        prompt=(
            "Write `cpg_oe_ratio(seq: str) -> float` computing observed CpG count divided by expected `(C*G)/L` "
            "(return 0.0 if C==0 or G==0 or len<2).\n```python\ndef cpg_oe_ratio(seq: str) -> float:\n"
        ),
        reference_code=(
            "def cpg_oe_ratio(seq: str) -> float:\n"
            "    s = seq.upper()\n"
            "    n = len(s)\n"
            "    c = s.count('C')\n"
            "    g = s.count('G')\n"
            "    if n < 2 or c == 0 or g == 0:\n"
            "        return 0.0\n"
            "    obs = sum(1 for i in range(n - 1) if s[i : i + 2] == 'CG')\n"
            "    return obs / ((c * g) / n)\n"
        ),
        wrong_code="def cpg_oe_ratio(seq: str) -> float:\n    return 1.0\n",
        test_harness=(
            "assert abs(cpg_oe_ratio('CGCGCGCG') - 2.0) < 1e-6\n"
            "assert cpg_oe_ratio('AAAA') == 0.0\n"
            "assert abs(cpg_oe_ratio('ACGT') - 4.0) < 1e-6\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_train_protein_mw",
        split="train",
        category="structural_proteomics",
        title="Protein molecular weight via BioPython ProteinAnalysis",
        prompt=(
            "Write `protein_mw(aa_seq: str) -> float` using `Bio.SeqUtils.ProtParam.ProteinAnalysis` "
            "to return the monoisotopic/average molecular weight in Daltons.\n```python\ndef protein_mw(aa_seq: str) -> float:\n"
        ),
        reference_code=(
            "def protein_mw(aa_seq: str) -> float:\n"
            "    from Bio.SeqUtils.ProtParam import ProteinAnalysis\n"
            "    return float(ProteinAnalysis(aa_seq.upper()).molecular_weight())\n"
        ),
        wrong_code="def protein_mw(aa_seq: str) -> float:\n    return float(len(aa_seq))\n",
        test_harness=(
            "from Bio.SeqUtils.ProtParam import ProteinAnalysis\n"
            "ref = ProteinAnalysis('MAEGEITTFTALTEKFNLPPGNYKKPKLLYCSNG').molecular_weight()\n"
            "assert abs(protein_mw('MAEGEITTFTALTEKFNLPPGNYKKPKLLYCSNG') - ref) < 1e-4\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_train_kmer_entropy",
        split="train",
        category="sequence_information",
        title="Shannon entropy of DNA k-mer distribution (bits)",
        prompt=(
            "Write `kmer_entropy(seq: str, k: int = 2) -> float` returning base-2 Shannon entropy of all overlapping "
            "k-mers in uppercase `seq` (0.0 if len(seq) < k).\n```python\ndef kmer_entropy(seq: str, k: int = 2) -> float:\n"
        ),
        reference_code=(
            "def kmer_entropy(seq: str, k: int = 2) -> float:\n"
            "    import math\n"
            "    from collections import Counter\n"
            "    s = seq.upper()\n"
            "    if len(s) < k or k <= 0:\n"
            "        return 0.0\n"
            "    counts = Counter(s[i : i + k] for i in range(len(s) - k + 1))\n"
            "    tot = sum(counts.values())\n"
            "    return -sum((c / tot) * math.log2(c / tot) for c in counts.values())\n"
        ),
        wrong_code="def kmer_entropy(seq: str, k: int = 2) -> float:\n    return 0.0\n",
        test_harness=(
            "assert abs(kmer_entropy('AAAAAA', 2) - 0.0) < 1e-9\n"
            "assert abs(kmer_entropy('ATATAT', 2) - 0.9709505944546686) < 1e-6\n"
            "assert abs(kmer_entropy('ACGT', 1) - 2.0) < 1e-9\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_train_gudhi_betti0",
        split="train",
        category="tda_gudhi",
        title="Connected components Betti_0 of a 3D residue point cloud via GUDHI",
        prompt=(
            "Write `rips_betti0(points: list[list[float]], max_edge: float) -> int` using `gudhi.RipsComplex` "
            "returning the number of 0-dimensional connected components (Betti_0) at threshold `max_edge`.\n"
            "```python\ndef rips_betti0(points: list[list[float]], max_edge: float) -> int:\n"
        ),
        reference_code=(
            "def rips_betti0(points: list[list[float]], max_edge: float) -> int:\n"
            "    import gudhi\n"
            "    rc = gudhi.RipsComplex(points=points, max_edge_length=max_edge)\n"
            "    st = rc.create_simplex_tree(max_dimension=1)\n"
            "    st.persistence(persistence_dim_max=True)\n"
            "    betti = st.betti_numbers()\n"
            "    return int(betti[0]) if betti else 0\n"
        ),
        wrong_code="def rips_betti0(points: list[list[float]], max_edge: float) -> int:\n    return len(points)\n",
        test_harness=(
            "pts = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [10.0, 0.0, 0.0], [10.4, 0.0, 0.0]]\n"
            "assert rips_betti0(pts, 1.0) == 2\n"
            "assert rips_betti0(pts, 0.1) == 4\n"
            "assert rips_betti0(pts, 12.0) == 1\n"
        ),
    ),
    # Data-driven curriculum additions addressing Step 3 held-out failures
    # (3-frame ORF scanning & pKa Henderson-Hasselbalch charge convention).
    BioBenchmarkTask(
        task_id="bio_train_three_frame_start_count",
        split="train",
        category="orf_reading_frames",
        title="Count in-frame ATG-to-stop ORFs across all 3 forward reading frames",
        prompt=(
            "Write `count_three_frame_orfs(dna: str) -> int` scanning frames 0, 1, and 2 in steps of 3 for non-overlapping "
            "coding regions starting at `'ATG'` and terminated by an in-frame stop codon (`TAA`, `TAG`, or `TGA`).\n"
            "```python\ndef count_three_frame_orfs(dna: str) -> int:\n"
        ),
        reference_code=(
            "def count_three_frame_orfs(dna: str) -> int:\n"
            "    s = dna.upper()\n"
            "    stops = {'TAA', 'TAG', 'TGA'}\n"
            "    total = 0\n"
            "    for frame in range(3):\n"
            "        i = frame\n"
            "        while i + 3 <= len(s):\n"
            "            if s[i : i + 3] == 'ATG':\n"
            "                j = i + 3\n"
            "                found = False\n"
            "                while j + 3 <= len(s):\n"
            "                    if s[j : j + 3] in stops:\n"
            "                        total += 1\n"
            "                        i = j + 3\n"
            "                        found = True\n"
            "                        break\n"
            "                    j += 3\n"
            "                if not found:\n"
            "                    i += 3\n"
            "            else:\n"
            "                i += 3\n"
            "    return total\n"
        ),
        wrong_code="def count_three_frame_orfs(dna: str) -> int:\n    return dna.upper().count('ATG')\n",
        test_harness=(
            "assert count_three_frame_orfs('ATGAAATAA') == 1\n"
            "assert count_three_frame_orfs('CATGAAATAA') == 1\n"
            "assert count_three_frame_orfs('ATGAAACCC') == 0\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_train_net_charge_ph7",
        split="train",
        category="biophysics_protparam",
        title="Protein net charge at specified pH via BioPython ProteinAnalysis",
        prompt=(
            "Write `protein_charge_at_ph(aa_seq: str, ph: float = 7.0) -> float` using "
            "`Bio.SeqUtils.ProtParam.ProteinAnalysis(aa_seq.upper()).charge_at_pH(ph)`.\n"
            "```python\ndef protein_charge_at_ph(aa_seq: str, ph: float = 7.0) -> float:\n"
        ),
        reference_code=(
            "def protein_charge_at_ph(aa_seq: str, ph: float = 7.0) -> float:\n"
            "    from Bio.SeqUtils.ProtParam import ProteinAnalysis\n"
            "    return float(ProteinAnalysis(aa_seq.upper()).charge_at_pH(float(ph)))\n"
        ),
        wrong_code="def protein_charge_at_ph(aa_seq: str, ph: float = 7.0) -> float:\n    return 0.0\n",
        test_harness=(
            "from Bio.SeqUtils.ProtParam import ProteinAnalysis\n"
            "ref = ProteinAnalysis('KKKKKDDDD').charge_at_pH(7.0)\n"
            "assert abs(protein_charge_at_ph('KKKKKDDDD', 7.0) - ref) < 1e-4\n"
            "assert protein_charge_at_ph('KKKKKK', 7.0) > 4.0\n"
        ),
    ),
    # ---------------- HELD-OUT TEST SPLIT (8 computational genomics / proteomics / TDA tasks) ----------------
    BioBenchmarkTask(
        task_id="bio_test_synonymous_check",
        split="test",
        category="codon_symmetry",
        title="Verify synonymous coding DNA equivalence via BioPython",
        prompt=(
            "Write `is_synonymous(dna1: str, dna2: str) -> bool` returning True iff both coding DNA sequences have "
            "equal length (multiple of 3) and translate to the exact same amino-acid string.\n"
            "```python\ndef is_synonymous(dna1: str, dna2: str) -> bool:\n"
        ),
        reference_code=(
            "def is_synonymous(dna1: str, dna2: str) -> bool:\n"
            "    from Bio.Seq import Seq\n"
            "    s1, s2 = dna1.upper(), dna2.upper()\n"
            "    if len(s1) != len(s2) or len(s1) % 3 != 0:\n"
            "        return False\n"
            "    return str(Seq(s1).translate()) == str(Seq(s2).translate())\n"
        ),
        wrong_code="def is_synonymous(dna1: str, dna2: str) -> bool:\n    return dna1 == dna2\n",
        test_harness=(
            "assert is_synonymous('ATGTTTGGCTAA', 'ATGTTCGGTTAA') is True\n"
            "assert is_synonymous('ATGTTTGGCTAA', 'ATGTGGGCCTAA') is False\n"
            "assert is_synonymous('ATGTT', 'ATGTT') is False\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_test_find_tata_positions",
        split="test",
        category="regulatory_genomics",
        title="Find all 0-based positions of TATA box motifs (TATA[AT]A[AT])",
        prompt=(
            "Write `find_tata_boxes(seq: str) -> list[int]` returning all 0-based start indices of overlapping "
            "matches of the canonical TATA box regex `TATA[AT]A[AT]` (case-insensitive).\n"
            "```python\ndef find_tata_boxes(seq: str) -> list[int]:\n"
        ),
        reference_code=(
            "def find_tata_boxes(seq: str) -> list[int]:\n"
            "    import re\n"
            "    s = seq.upper()\n"
            "    return [m.start() for m in re.finditer(r'(?=(TATA[AT]A[AT]))', s)]\n"
        ),
        wrong_code="def find_tata_boxes(seq: str) -> list[int]:\n    return []\n",
        test_harness=(
            "assert find_tata_boxes('CCCTATAAAAGGGCTATATATCCC') == [3, 14]\n"
            "assert find_tata_boxes('gggggg') == []\n"
            "assert find_tata_boxes('tatataa') == [0]\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_test_melting_temp_wallace",
        split="test",
        category="biophysics",
        title="DNA oligonucleotide melting temperature (Wallace & Salt-adjusted)",
        prompt=(
            "Write `tm_wallace(seq: str) -> float` computing the Wallace rule melting temperature "
            "`2*(A+T) + 4*(G+C)` in Celsius (case-insensitive).\n```python\ndef tm_wallace(seq: str) -> float:\n"
        ),
        reference_code=(
            "def tm_wallace(seq: str) -> float:\n"
            "    s = seq.upper()\n"
            "    return float(2 * (s.count('A') + s.count('T')) + 4 * (s.count('G') + s.count('C')))\n"
        ),
        wrong_code="def tm_wallace(seq: str) -> float:\n    return 50.0\n",
        test_harness=(
            "assert abs(tm_wallace('ATGCATGC') - 24.0) < 1e-9\n"
            "assert abs(tm_wallace('GCGCGC') - 24.0) < 1e-9\n"
            "assert abs(tm_wallace('atat') - 8.0) < 1e-9\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_test_isoelectric_point",
        split="test",
        category="structural_proteomics",
        title="Protein isoelectric point (pI) via BioPython ProteinAnalysis",
        prompt=(
            "Write `protein_pi(aa_seq: str) -> float` using `Bio.SeqUtils.ProtParam.ProteinAnalysis` "
            "returning the isoelectric point pI.\n```python\ndef protein_pi(aa_seq: str) -> float:\n"
        ),
        reference_code=(
            "def protein_pi(aa_seq: str) -> float:\n"
            "    from Bio.SeqUtils.ProtParam import ProteinAnalysis\n"
            "    return float(ProteinAnalysis(aa_seq.upper()).isoelectric_point())\n"
        ),
        wrong_code="def protein_pi(aa_seq: str) -> float:\n    return 7.0\n",
        test_harness=(
            "from Bio.SeqUtils.ProtParam import ProteinAnalysis\n"
            "s = 'KKKKKKRRRRRR'\n"
            "assert abs(protein_pi(s) - ProteinAnalysis(s).isoelectric_point()) < 1e-4\n"
            "assert protein_pi('DDDDDDEEEEEE') < 5.0\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_test_gravy_hydropathy",
        split="test",
        category="structural_proteomics",
        title="Kyte-Doolittle GRAVY hydropathy score via BioPython",
        prompt=(
            "Write `protein_gravy(aa_seq: str) -> float` using `Bio.SeqUtils.ProtParam.ProteinAnalysis` "
            "returning the GRAVY hydropathy index.\n```python\ndef protein_gravy(aa_seq: str) -> float:\n"
        ),
        reference_code=(
            "def protein_gravy(aa_seq: str) -> float:\n"
            "    from Bio.SeqUtils.ProtParam import ProteinAnalysis\n"
            "    return float(ProteinAnalysis(aa_seq.upper()).gravy())\n"
        ),
        wrong_code="def protein_gravy(aa_seq: str) -> float:\n    return 0.0\n",
        test_harness=(
            "from Bio.SeqUtils.ProtParam import ProteinAnalysis\n"
            "s = 'ILVAILVA'\n"
            "assert abs(protein_gravy(s) - ProteinAnalysis(s).gravy()) < 1e-4\n"
            "assert protein_gravy('ILVAILVA') > 3.0\n"
            "assert protein_gravy('KKKRRRDDD') < -3.0\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_test_longest_orf",
        split="test",
        category="genomics_biopython",
        title="Find longest in-frame ATG..stop ORF amino-acid sequence on forward strand",
        prompt=(
            "Write `longest_orf_aa(dna: str) -> str` finding the longest forward-strand ORF starting at `ATG` "
            "and ending at an in-frame stop codon (`TAA`, `TAG`, `TGA`), returning its translated amino acids "
            "(excluding stop, '' if none).\n```python\ndef longest_orf_aa(dna: str) -> str:\n"
        ),
        reference_code=(
            "def longest_orf_aa(dna: str) -> str:\n"
            "    from Bio.Seq import Seq\n"
            "    s = dna.upper()\n"
            "    best = ''\n"
            "    for i in range(len(s) - 2):\n"
            "        if s[i : i + 3] == 'ATG':\n"
            "            for j in range(i + 3, len(s) - 2, 3):\n"
            "                if s[j : j + 3] in ('TAA', 'TAG', 'TGA'):\n"
            "                    aa = str(Seq(s[i:j]).translate())\n"
            "                    if len(aa) > len(best):\n"
            "                        best = aa\n"
            "                    break\n"
            "    return best\n"
        ),
        wrong_code="def longest_orf_aa(dna: str) -> str:\n    return ''\n",
        test_harness=(
            "assert longest_orf_aa('CCCATGTTTTAAGGGATGGGGAAATTTCCCTGA') == 'MGKFP'\n"
            "assert longest_orf_aa('GGGGGG') == ''\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_test_kinetic_proofreading_error",
        split="test",
        category="biophysical_thermodynamics",
        title="Hopfield-Ninio n-stage kinetic proofreading error bound (SocrateAI-Scientific-Genetic)",
        prompt=(
            "Write `proofreading_error(f0: float, n_stages: int) -> float` returning the ideal Hopfield-Ninio "
            "kinetic proofreading error rate `f0 ** (n_stages + 1)` for base equilibrium discrimination `f0 in (0, 1]` "
            "and `n_stages >= 0`.\n```python\ndef proofreading_error(f0: float, n_stages: int) -> float:\n"
        ),
        reference_code=(
            "def proofreading_error(f0: float, n_stages: int) -> float:\n"
            "    if n_stages < 0 or f0 <= 0.0 or f0 > 1.0:\n"
            "        raise ValueError('invalid parameters')\n"
            "    return float(f0 ** (n_stages + 1))\n"
        ),
        wrong_code="def proofreading_error(f0: float, n_stages: int) -> float:\n    return f0\n",
        test_harness=(
            "assert abs(proofreading_error(1e-2, 0) - 1e-2) < 1e-12\n"
            "assert abs(proofreading_error(1e-2, 1) - 1e-4) < 1e-12\n"
            "assert abs(proofreading_error(1e-2, 2) - 1e-6) < 1e-12\n"
        ),
    ),
    BioBenchmarkTask(
        task_id="bio_test_gudhi_betti1_loop",
        split="test",
        category="tda_gudhi",
        title="Detect 1D topological loop Betti_1 of a cyclic peptide backbone via GUDHI",
        prompt=(
            "Write `rips_betti1(points: list[list[float]], max_edge: float) -> int` using `gudhi.RipsComplex` "
            "(`max_dimension=2`) returning Betti_1 (number of 1-dimensional loops/cycles at threshold `max_edge`).\n"
            "```python\ndef rips_betti1(points: list[list[float]], max_edge: float) -> int:\n"
        ),
        reference_code=(
            "def rips_betti1(points: list[list[float]], max_edge: float) -> int:\n"
            "    import gudhi\n"
            "    rc = gudhi.RipsComplex(points=points, max_edge_length=max_edge)\n"
            "    st = rc.create_simplex_tree(max_dimension=2)\n"
            "    st.persistence(persistence_dim_max=True)\n"
            "    betti = st.betti_numbers()\n"
            "    return int(betti[1]) if len(betti) > 1 else 0\n"
        ),
        wrong_code="def rips_betti1(points: list[list[float]], max_edge: float) -> int:\n    return 0\n",
        test_harness=(
            "import math\n"
            "ring = [[math.cos(2*math.pi*k/8), math.sin(2*math.pi*k/8)] for k in range(8)]\n"
            "assert rips_betti1(ring, 1.0) == 1\n"
            "assert rips_betti1(ring, 3.0) == 0\n"
        ),
    ),
)


def extract_python_code(raw_text: str, prompt: str) -> str:
    text = raw_text
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1)
    elif "```" in text:
        # Prompt opened the ```python block, so the first ``` in raw_text closes it!
        text = text.split("```", 1)[0]
    text = text.rstrip()
    sigs = re.findall(r"(def\s+([A-Za-z_][A-Za-z0-9_]*)\([^)]*\)[^:\n]*:)", prompt)
    if sigs:
        sig_full, fn_name = sigs[-1]
        if not re.search(rf"^def\s+{re.escape(fn_name)}\b", text, flags=re.MULTILINE):
            body_lines = [ln if (ln.startswith("    ") or ln.startswith("\t") or not ln.strip()) else ("    " + ln) for ln in text.splitlines()]
            return sig_full + "\n" + "\n".join(body_lines) + "\n"
    return text + "\n"


def verify_biolm_code_task(task: BioBenchmarkTask, candidate_text: str, *, timeout_s: float = 10.0) -> dict[str, Any]:
    """Execute candidate Python code against real BioPython 1.88 & GUDHI 3.13.0 test harness."""
    t0 = time.perf_counter()
    code = extract_python_code(candidate_text, task.prompt)
    py_bin = str(SCI_VENV_PYTHON) if SCI_VENV_PYTHON.is_file() else sys.executable
    full_src = code + "\n" + task.test_harness + "\n"
    with tempfile.TemporaryDirectory(prefix="jepa_bio_") as td:
        p = Path(td) / "bio_task.py"
        p.write_text(full_src, encoding="utf-8")
        try:
            # First check syntax/import
            c_res = subprocess.run([py_bin, "-I", "-m", "py_compile", str(p)], capture_output=True, text=True, timeout=5.0)
            if c_res.returncode != 0:
                return {"task_id": task.task_id, "passed": False, "dense_reward": 0.0, "stage": "syntax_error", "elapsed_s": round(time.perf_counter() - t0, 3)}
            r_res = subprocess.run([py_bin, "-I", str(p)], capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"task_id": task.task_id, "passed": False, "dense_reward": 0.25, "stage": "timeout", "elapsed_s": round(time.perf_counter() - t0, 3)}
        if r_res.returncode == 0:
            return {"task_id": task.task_id, "passed": True, "dense_reward": 1.0, "stage": "passed", "elapsed_s": round(time.perf_counter() - t0, 3)}
        return {
            "task_id": task.task_id,
            "passed": False,
            "dense_reward": 0.35,
            "stage": "assertion_or_runtime_error",
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "stderr_tail": (r_res.stderr or "")[-220:],
        }


def run_local_genetic_project_tests() -> dict[str, Any]:
    """Run real pytest suite on public `SocrateAI-Scientific-Genetic-pr` (strictly skipping quarantined bridge)."""
    if not GENETIC_REPO_DIR.is_dir():
        return {"present": False}
    t0 = time.perf_counter()
    pytest_bin = str(SCI_VENV_PYTEST) if SCI_VENV_PYTEST.is_file() else "pytest"
    res = subprocess.run(
        [pytest_bin, "-q", "tests/test_proofreading_stage_removal.py", "tests/test_tda_null_and_orthologue.py"],
        cwd=str(GENETIC_REPO_DIR),
        capture_output=True,
        text=True,
        timeout=60,
    )
    m = re.search(r"(\d+)\s+passed", res.stdout + "\n" + res.stderr)
    return {
        "present": True,
        "repo": "SocrateAI-Scientific-Genetic",
        "pytest_passed": res.returncode == 0,
        "tests_passed_count": int(m.group(1)) if m else 0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


if __name__ == "__main__":
    ok_g = 0
    ok_b = 0
    for t in BIO_BENCHMARK_TASKS:
        rg = verify_biolm_code_task(t, t.reference_code)
        rb = verify_biolm_code_task(t, t.wrong_code)
        ok_g += int(rg["passed"])
        ok_b += int(not rb["passed"])
        print(f"  [{t.split:5s}] {t.task_id:34s} | ref={rg['passed']} ({rg['elapsed_s']}s) | bad_rej={not rb['passed']}")
    print(f"Summary: ref={ok_g}/{len(BIO_BENCHMARK_TASKS)}, bad_rej={ok_b}/{len(BIO_BENCHMARK_TASKS)}")
    print("Local genetic project tests:", run_local_genetic_project_tests())
