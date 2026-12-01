#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Run 6: Overnight Multi-Corpus & Multi-Scale JEPA-LeanLM Training Campaign on Tesla T4.

Scales Run 5 (Qwen3-0.6B, 25k pairs, 600 steps) along THREE axes simultaneously for nocturnal T4 training:
  1. Massive Expanded Multi-Domain Corpus (~80,000–100,000+ strictly SHA-256 deduplicated pairs, 6 domains):
       - `lean4_mathlib`    : Stratified sample across ALL Mathlib 4 subtrees + Batteries + Aesop (~20k zero-sorry pairs).
       - `lean4_frontier`   : Uncapped/expanded 15 Disk-2 frontier Lean 4 repos (FLT, Navier-Stokes, Euler, OAI-Math,
                              PhysLib, TNLean, Atlas-Lean, Alpoge-RH, Kontorovich-PNT, Robin1984-RH, SLT, Quantumlib,
                              Ten-Proofs, Prime-Gaps) + public SocrateAI scientific Lean 4 repos (DualScale, K3-DarkMatter,
                              MechanicaFluidorum, QuantumFluids, Elenchus, LeanFlow, HiveMind/lean4) (~28k+ zero-sorry pairs).
       - `math_reasoning`   : `hoskinson-center/proofnet` + `AI-MO/NuminaMath-CoT` (12k) + `openai/gsm8k` (6k).
       - `physics_chem_sci` : `camel-ai/physics` (6k) + `camel-ai/chemistry` (5k) + `allenai/sciq` (4k)
                              + `ccdv/arxiv-summarization` (2.5k).
       - `bio_genomics`     : `qiaojin/PubMedQA` (1k) + `openlifescienceai/medmcqa` (4k)
                              + `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised` (3k).
       - `code_security`    : AST-verified `flytech/python-codes-25k` (8k) + `HuggingFaceH4/CodeAlpaca_20K` (4k)
                              + `CyberNative/Code_Vulnerability_Security_DPO` (3k secure pairs + authentic vulnerable hard negatives!)
                              + `mbpp` + `openai_humaneval` + `KernelBench` + `HiveMind/src/` Python.
  2. Dual Strictly Disjoint Prose Calibration & Forgetting Evaluation:
       - Calibration D_0: 128 validation passages from `Salesforce/wikitext` (`wikitext-2-raw-v1`).
       - Held-out Prose 1: 128 strictly disjoint `test` passages from `Salesforce/wikitext` (D_wiki_test ∩ D_0 = ∅).
       - Held-out Prose 2: 128 completely independent prose passages from `EleutherAI/lambada_openai`.
  3. Dual Authentic Non-Trivial Semantic Trap Benchmarks (zero synthetic `sorry`/`admit` regex bypasses):
       - Lean 4 40-Trap Semantic Benchmark (Type-I drift, Type-II vacuity, Type-III authentic swapped proofs).
       - Code-Security 40-Trap Real DPO Benchmark (held-out `CyberNative` secure `chosen` vs vulnerable `rejected` code).
  4. Multi-Scale Overnight T4 Curriculum (hard >= 4,300 MiB free VRAM guard + atomic resume after every arm/milestone):
       - Stage 6A (`Qwen/Qwen3-0.6B`, 596M, 4L r=32 LoRA): 2,400 steps (=19,200 pairs) per arm comparing
         `NTP_Unproj` vs `NTP_P0` vs `JEPA_InfoNCE_STP_Trap_P0` (eval trajectory + checkpoints at 600/1200/1800/2400 steps).
       - Stage 6B (`Qwen/Qwen2.5-Coder-1.5B-Instruct`, 1.54B, 6L r=32 LoRA on `o_proj`/`gate_proj`/`up_proj` where d_in=1536
         so exact multi-layer P_0 takes only ~113 MiB total!): 6-arm controlled factorial (300 steps, B_eff=8).
       - Stage 6C (`Qwen/Qwen2.5-Coder-1.5B-Instruct`, 1.54B): Flagship 1,600-step long-horizon training comparing
         `Flagship_Qwen15B_NTP_Unproj_1600s` vs `Flagship_Qwen15B_JEPA_InfoNCE_STP_Trap_P0_1600s` (eval + checkpoint every 400 steps).
"""

from __future__ import annotations

import argparse
import ast
import gc
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.request
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hivemind.jepa.jepa_leanlm_server import (  # noqa: E402
    _extract_identifiers,
    harvest_user_and_frontier_lean4_index,
)
from hivemind.jepa.jepa_leanlm_v2_optimizer import (  # noqa: E402
    HybridRidgeMLPPredictor,
    compute_epistemic_trap_margin_loss,
    extract_lean4_tactic_skeleton,
    fit_hybrid_ridge_mlp_predictor,
)
from hivemind.jepa.latent_jepa_wsp_critic import (  # noqa: E402
    compute_payload_sha256,
    fit_frozen_jepa_predictor_closed_form,
)
from hivemind.jepa.lean4_corpus_jepa_pipeline import (  # noqa: E402
    DEFAULT_DISK2_LEAN_SOURCES_ROOT,
    DEFAULT_DISK2_OUTPUT_DIR,
    TESLA_T4_FREE_VRAM_FLOOR_MIB,
    assign_deterministic_split,
    extract_flt_paired_records_from_disk2,
    extract_openai_pde_paired_records_from_disk2,
    extract_recursive_lean4_repo_pairs_from_disk2,
)
from hivemind.jepa.nullspace_jepa_rescuer import (  # noqa: E402
    measure_rankme_and_cosine_isotropy,
)
from hivemind.jepa.pairs import pair_term  # noqa: E402
from hivemind.jepa.spec import JepaSpec  # noqa: E402
from hivemind.jepa.stp import stp_term  # noqa: E402

from run_jepa_leanlm_scaleup_run5_t4 import (  # noqa: E402
    HF_HUB_ROOT,
    QWEN3_06B_LOCAL_DIR,
    ProjectedLoRALinear,
    ResidualMLPPredictor,
    _is_public_clean,
    alpha_rename_lean4_signature,
    bootstrap_ci_95,
    build_realistic_semantic_traps,
    check_vram_guard,
    compute_auroc,
    evict_local_ollama_if_loaded,
    harvest_ast_verified_hivemind_python_pairs,
    load_wikitext2_disjoint_prose,
    masked_mean_pool,
    sattolo_derangement,
)

# ---------------------------------------------------------------------------
# Constants, Local Snapshots & Hyperparameters
# ---------------------------------------------------------------------------

QWEN25_CODER_15B_LOCAL_DIR = Path(
    "/home/callensxavier_gmail_com/.cache/huggingface/hub/"
    "models--Qwen--Qwen2.5-Coder-1.5B-Instruct/snapshots/2e1fd397ee46e1388853d2af2c993145b0f1098a"
)
QWEN25_BASE_15B_LOCAL_DIR = Path(
    "/home/callensxavier_gmail_com/.cache/huggingface/hub/"
    "models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323"
)
MATHLIB_ROOT = Path("/mnt/disks/disk-socrateai-local-1/mensura-lean-packages/mathlib/Mathlib")
BATTERIES_ROOT = Path("/mnt/disks/disk-socrateai-local-1/mensura-lean-packages/batteries/Batteries")
AESOP_ROOT = Path("/mnt/disks/disk-socrateai-local-1/mensura-lean-packages/aesop/Aesop")
EXTRA_PUBLIC_LEAN_REPOS: tuple[tuple[Path, str, int], ...] = (
    (Path("/mnt/disks/disk-socrateai-local-1/leanmaster/contrib-openai-math-2026-10-10"), "contrib_oai_math", 2500),
    (Path("/mnt/disks/disk-socrateai-local-1/leanmaster/SocrateAI-Scientific-QuantumFluids"), "socrate_quantumfluids", 500),
    (Path("/mnt/disks/disk-socrateai-local-1/SocrateAI-Scientific-MechanicaFluidorum"), "socrate_mechanica", 600),
    (Path("/mnt/disks/disk-socrateai-local-1/SocrateAI-Scientific-Elenchus"), "socrate_elenchus", 300),
    (Path("/mnt/disks/disk-socrateai-local-1/SocrateAI-Scientific-Agora-LeanFlow"), "socrate_leanflow", 200),
    (Path("/home/callensxavier_gmail_com/SocrateAI-Scientific-DualScaleSimulator/lean_foundation"), "socrate_dualscale_found", 400),
    (Path("/home/callensxavier_gmail_com/SocrateAI-Scientific-DualScaleSimulator/proofs"), "socrate_dualscale_proofs", 600),
    (Path("/home/callensxavier_gmail_com/SocrateAI-Scientific-Agora-K3-DarkMatter/lean4_formal_proofs"), "socrate_k3_darkmatter", 800),
    (ROOT / "lean4", "hivemind_lean4_specs", 500),
)

CORPUS_CACHE_PATH = DEFAULT_DISK2_OUTPUT_DIR / "run6_multidomain_corpus_cache.jsonl"
SECURITY_TRAPS_CACHE_PATH = DEFAULT_DISK2_OUTPUT_DIR / "run6_code_security_traps_cache.json"
PROGRESS_PATH = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_LEANLM_RUN6_OVERNIGHT_PROGRESS.json"
DISK2_RECEIPT_PATH = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_LEANLM_RUN6_OVERNIGHT_MULTICORPUS_RECEIPT.json"
REPO_RECEIPT_PATH = ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_RUN6_OVERNIGHT_MULTICORPUS_RECEIPT.json"

DOMAIN_WEIGHTS: dict[str, float] = {
    "lean4_mathlib": 0.25,
    "lean4_frontier": 0.25,
    "math_reasoning": 0.15,
    "physics_chem_sci": 0.12,
    "bio_genomics": 0.10,
    "code_security": 0.13,
}

ALL_DOMAINS: tuple[str, ...] = tuple(DOMAIN_WEIGHTS.keys())
LORA_RANK: int = 32
LORA_ALPHA: float = 64.0
MAX_SEQ_LEN: int = 192
VIEW_SEQ_LEN: int = 96
P0_VARIANCE_THRESHOLD: float = 0.95
P0_MAX_K_RATIO: float = 0.85

# Stage 6A: Qwen3-0.6B (596M) Long-Horizon Overnight Curriculum
STAGE6A_LAYERS: tuple[int, ...] = (24, 25, 26, 27)
STAGE6A_STEPS: int = 3000
STAGE6A_EVAL_EVERY: int = 600
STAGE6A_LR: float = 2.5e-4

# Stage 6B & 6C: Qwen2.5-Coder-1.5B-Instruct (1.54B) 2-Seed Scale-Up Factorial + 2,400-Step Flagship
STAGE6B_LAYERS: tuple[int, ...] = (22, 23, 24, 25, 26, 27)
STAGE6B_SEEDS: tuple[int, ...] = (20261130, 20261201)
STAGE6B_FACTORIAL_STEPS: int = 300
STAGE6B_LR: float = 2.0e-4
STAGE6C_FLAGSHIP_STEPS: int = 2400
STAGE6C_EVAL_EVERY: int = 400
STAGE6C_LR: float = 1.8e-4

# Stage 6D: Qwen2.5-1.5B (Base 1.54B) Base-vs-Instruct Controlled Comparison
STAGE6D_FACTORIAL_STEPS: int = 300
STAGE6D_FLAGSHIP_STEPS: int = 1600
STAGE6D_EVAL_EVERY: int = 400
STAGE6D_LR: float = 1.8e-4

# Stage 6E: Deep Multi-Epoch Overnight Continuation Waves (fills remaining 10h wall-clock budget)
STAGE6E_WAVE_STEPS: int = 800
STAGE6E_EVAL_EVERY: int = 400
STAGE6E_WAVE_LR: float = 1.0e-4
STAGE6E_MAX_WAVES: int = 12


# ---------------------------------------------------------------------------
# Expanded Multi-Domain Corpus Harvesting (~80k–100k+ SHA-256 Deduplicated)
# ---------------------------------------------------------------------------


def load_lambada_prose_eval(*, n_eval: int = 128) -> tuple[list[str], dict[str, Any]]:
    """Load an independent English prose evaluation set from locally cached `EleutherAI/lambada_openai`."""
    pqs = sorted(
        glob.glob(str(HF_HUB_ROOT / "datasets--EleutherAI--lambada_openai/snapshots/**/*.parquet"), recursive=True)
    )
    if not pqs:
        return [], {"dataset": "EleutherAI/lambada_openai", "count": 0, "available": False}
    tbl = pq.read_table(pqs[0], columns=["text"])
    passages: list[str] = []
    seen: set[str] = set()
    for raw in tbl.column("text").to_pylist():
        s = re.sub(r"\s+", " ", str(raw or "")).strip()
        if not (180 <= len(s) <= 1400):
            continue
        h = hashlib.sha256(s.encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        passages.append(s)
        if len(passages) >= n_eval:
            break
    return passages, {
        "dataset": "EleutherAI/lambada_openai",
        "count": len(passages),
        "available": True,
    }


def harvest_stratified_mathlib_pairs(
    mathlib_root: Path = MATHLIB_ROOT,
    *,
    max_total_pairs: int = 18000,
    seed: int = 20261130,
) -> list[dict[str, Any]]:
    """Deterministically harvest zero-`sorry` Lean 4 theorems stratified across ALL Mathlib 4 subtrees."""
    if not mathlib_root.is_dir():
        return []
    subdirs = sorted([p for p in mathlib_root.iterdir() if p.is_dir() and not p.name.startswith(".")])
    if not subdirs:
        return extract_recursive_lean4_repo_pairs_from_disk2(
            mathlib_root, source_tag="mathlib4", max_pairs=max_total_pairs
        )
    # Allocate balanced quota per top-level Mathlib domain (Algebra, Analysis, NumberTheory, Topology, ...)
    per_sub_cap = max(250, int(math.ceil(max_total_pairs / float(len(subdirs)) * 1.45)))
    rng = random.Random(seed)
    all_recs: list[dict[str, Any]] = []
    for sub in subdirs:
        if len(all_recs) >= max_total_pairs:
            break
        recs = extract_recursive_lean4_repo_pairs_from_disk2(
            sub, source_tag=f"mathlib4_{sub.name.lower()}", max_pairs=per_sub_cap
        )
        rng.shuffle(recs)
        take = min(len(recs), max(1, max_total_pairs - len(all_recs)))
        all_recs.extend(recs[:take])
    return all_recs[:max_total_pairs]


def _strip_code_fence(text: str) -> str:
    s = text.strip()
    if "```python" in s:
        s = s.split("```python", 1)[1].split("```", 1)[0].strip()
    elif "```" in s:
        parts = s.split("```")
        if len(parts) >= 3:
            body = parts[1]
            # drop optional language tag on first line
            lines = body.splitlines()
            if lines and re.match(r"^[A-Za-z0-9_+#.-]{1,18}$", lines[0].strip()):
                body = "\n".join(lines[1:])
            s = body.strip()
    return s


RUN6_PRIVATE_EXCLUSION_TOKENS: tuple[str, ...] = (
    "veridial",
    "veridials",
    "sundial",
    "optimal_energy",
    "optimal energy",
    "optimal_universality",
    "optimalenergy",
)


def is_run6_public_clean(*texts: str) -> bool:
    for t in texts:
        if not t:
            continue
        low = t.lower()
        if not _is_public_clean(low) or any(tok in low for tok in RUN6_PRIVATE_EXCLUSION_TOKENS):
            return False
    return True


def harvest_run6_massive_corpus(
    *,
    cache_path: Path = CORPUS_CACHE_PATH,
    sec_traps_cache_path: Path = SECURITY_TRAPS_CACHE_PATH,
    force_rebuild: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Harvest ~80k–100k+ SHA-256 deduplicated pairs across 6 scientific/formal domains + real DPO security traps."""
    if not force_rebuild and cache_path.is_file() and sec_traps_cache_path.is_file():
        records: list[dict[str, Any]] = []
        counts_by_source: dict[str, int] = {}
        with open(cache_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                records.append(row)
                src = str(row.get("source", "unknown"))
                counts_by_source[src] = counts_by_source.get(src, 0) + 1
        sec_traps = json.loads(sec_traps_cache_path.read_text(encoding="utf-8"))
        if len(records) >= 40000:
            return records, sec_traps, counts_by_source

    raw_records: list[dict[str, Any]] = []
    sec_traps_raw: list[dict[str, Any]] = []

    def _add(
        item_id: str,
        view_a: str,
        view_b: str,
        domain: str,
        source: str,
        *,
        rejected_trap: str | None = None,
    ) -> None:
        va = view_a.strip()
        vb = view_b.strip()
        if len(va) < 16 or len(vb) < 16 or len(va) + len(vb) > 3000:
            return
        if not is_run6_public_clean(item_id, source, va, vb, rejected_trap or ""):
            return
        rec: dict[str, Any] = {
            "item_id": item_id,
            "view_a": va,
            "view_b": vb,
            "domain": domain,
            "source": source,
        }
        if rejected_trap and len(rejected_trap.strip()) >= 16 and is_run6_public_clean(rejected_trap):
            rec["rejected_trap"] = rejected_trap.strip()[:1400]
        raw_records.append(rec)

    # ------------------------------------------------------------------
    # DOMAIN 1: `lean4_mathlib` (Stratified Mathlib 4 + Batteries + Aesop)
    # ------------------------------------------------------------------
    for r in harvest_stratified_mathlib_pairs(MATHLIB_ROOT, max_total_pairs=18000):
        _add(str(r["item_id"]), str(r["theorem_signature"]), str(r["proof_term"]), "lean4_mathlib", str(r["source"]))
    for extra_root, tag, cap in (
        (BATTERIES_ROOT, "lean4_batteries", 1500),
        (AESOP_ROOT, "lean4_aesop", 1000),
    ):
        if extra_root.is_dir():
            for r in extract_recursive_lean4_repo_pairs_from_disk2(extra_root, source_tag=tag, max_pairs=cap):
                _add(str(r["item_id"]), str(r["theorem_signature"]), str(r["proof_term"]), "lean4_mathlib", tag)

    # ------------------------------------------------------------------
    # DOMAIN 2: `lean4_frontier` (15 Disk-2 Frontier Repos + Public Scientific Repos)
    # ------------------------------------------------------------------
    for jsonl_path in (
        DEFAULT_DISK2_OUTPUT_DIR / "lean4_flt_navierstokes_jepa_corpus.jsonl",
        DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_user_and_frontier_index.jsonl",
    ):
        if not jsonl_path.is_file():
            continue
        with open(jsonl_path, encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                va = str(row.get("view_a_spec") or row.get("theorem_signature") or "")
                vb = str(row.get("view_b_target") or row.get("proof_term") or "")
                if any(b in vb for b in ("sorry", "admit", "sorryAx", "native_decide")):
                    continue
                src = str(row.get("source") or row.get("repo_name") or "disk2_lean4")
                iid = str(row.get("item_id") or f"disk2_{src}_{idx}")
                _add(iid, va, vb, "lean4_frontier", src)

    lean_root = DEFAULT_DISK2_LEAN_SOURCES_ROOT
    if (lean_root / "anthropics-flt" / "P2M" / "Sol").is_dir():
        for r in extract_flt_paired_records_from_disk2(lean_root / "anthropics-flt", max_pairs=7500):
            _add(str(r["item_id"]), str(r["theorem_signature"]), str(r["proof_term"]), "lean4_frontier", "anthropics_flt")
    if (lean_root / "openai-navierstokes" / "NavierStokes").is_dir():
        for r in extract_openai_pde_paired_records_from_disk2(
            lean_root / "openai-navierstokes", subdir="NavierStokes", source_tag="openai_navierstokes", max_pairs=3200
        ):
            _add(str(r["item_id"]), str(r["theorem_signature"]), str(r["proof_term"]), "lean4_frontier", "openai_navierstokes")
    if (lean_root / "openai-navierstokes" / "Euler").is_dir():
        for r in extract_openai_pde_paired_records_from_disk2(
            lean_root / "openai-navierstokes", subdir="Euler", source_tag="openai_euler", max_pairs=3200
        ):
            _add(str(r["item_id"]), str(r["theorem_signature"]), str(r["proof_term"]), "lean4_frontier", "openai_euler")

    for rel_sub, tag, cap in (
        ("openai-math/lean/OAI", "openai_math", 5000),
        ("physlib/Physlib", "physlib", 3000),
        ("tnlean/TNLean", "tnlean", 2000),
        ("atlas-lean/v1", "atlas_lean", 2500),
        ("anthropics-alpoge-riemann-hypothesis/src", "anthropics_alpoge_rh", 2000),
        ("kontorovich-pnt", "kontorovich_pnt", 1000),
        ("robin1984-rh", "robin1984_rh", 1000),
        ("lean-stat-learning-theory/SLT", "lean_slt", 1000),
        ("lean-quantum/Quantumlib", "lean_quantum", 600),
        ("openai-ten-proofs", "openai_ten_proofs", 400),
        ("openai-prime-gaps-186", "openai_prime_gaps", 400),
    ):
        p = lean_root / rel_sub
        if p.is_dir():
            for r in extract_recursive_lean4_repo_pairs_from_disk2(p, source_tag=tag, max_pairs=cap):
                _add(str(r["item_id"]), str(r["theorem_signature"]), str(r["proof_term"]), "lean4_frontier", tag)

    for extra_path, tag, cap in EXTRA_PUBLIC_LEAN_REPOS:
        if extra_path.is_dir():
            for r in extract_recursive_lean4_repo_pairs_from_disk2(extra_path, source_tag=tag, max_pairs=cap):
                _add(str(r["item_id"]), str(r["theorem_signature"]), str(r["proof_term"]), "lean4_frontier", tag)

    try:
        user_items = harvest_user_and_frontier_lean4_index(output_dir=DEFAULT_DISK2_OUTPUT_DIR)
        for it in user_items:
            if not _is_public_clean(it.repo_name) or not _is_public_clean(it.theorem_signature):
                continue
            _add(it.item_id, it.theorem_signature, it.proof_term, "lean4_frontier", it.repo_name)
    except Exception:
        pass

    # ------------------------------------------------------------------
    # DOMAIN 3: `math_reasoning` (ProofNet + NuminaMath-CoT 12k + GSM8K 6k)
    # ------------------------------------------------------------------
    for pf in sorted(
        glob.glob(str(HF_HUB_ROOT / "datasets--hoskinson-center--proofnet/snapshots/**/*.parquet"), recursive=True)
    ):
        tbl = pq.read_table(pf)
        for i in range(tbl.num_rows):
            nl_s = str(tbl["nl_statement"][i].as_py() or "").strip()
            f_s = str(tbl["formal_statement"][i].as_py() or "").strip()
            nl_p = str(tbl["nl_proof"][i].as_py() or "").strip()
            if nl_s and (f_s or nl_p):
                va = f"-- ProofNet formalization\n{nl_s}\n{f_s}".strip()
                vb = nl_p if len(nl_p) >= 24 else f_s
                _add(f"proofnet_{Path(pf).parent.name}_{i:04d}", va, vb, "math_reasoning", "hf_proofnet")

    numina_files = sorted(glob.glob(str(HF_HUB_ROOT / "datasets--AI-MO--NuminaMath-CoT/snapshots/*/*/train-*.parquet")))
    if numina_files:
        rng_n = random.Random(20261130)
        added_n = 0
        for nf in numina_files:
            if added_n >= 12000:
                break
            tbl = pq.read_table(nf, columns=["problem", "solution"])
            cand = rng_n.sample(range(tbl.num_rows), min(24000, tbl.num_rows))
            for i in cand:
                if added_n >= 12000:
                    break
                prob = str(tbl["problem"][i].as_py() or "").strip()
                sol = str(tbl["solution"][i].as_py() or "").strip()
                if 24 <= len(prob) <= 800 and 32 <= len(sol) <= 1500:
                    _add(f"numina_{Path(nf).stem}_{i:06d}", f"Problem:\n{prob}", f"Solution:\n{sol}", "math_reasoning", "hf_numina_math_cot")
                    added_n += 1

    for gf in sorted(glob.glob(str(HF_HUB_ROOT / "datasets--openai--gsm8k/snapshots/**/*.parquet"), recursive=True)):
        tbl = pq.read_table(gf, columns=["question", "answer"])
        for i in range(min(tbl.num_rows, 6000)):
            q = str(tbl["question"][i].as_py() or "").strip()
            a = str(tbl["answer"][i].as_py() or "").strip()
            if 20 <= len(q) <= 800 and 24 <= len(a) <= 1400:
                _add(f"gsm8k_{Path(gf).stem}_{i:05d}", f"Math Question:\n{q}", f"Reasoning:\n{a}", "math_reasoning", "hf_gsm8k")

    # ------------------------------------------------------------------
    # DOMAIN 4: `physics_chem_sci` (CAMEL Physics + Chemistry + SciQ + ArXiv)
    # ------------------------------------------------------------------
    for dname, tag, cap, seed_c in (
        ("datasets--camel-ai--physics", "hf_camel_physics", 6000, 20261202),
        ("datasets--camel-ai--chemistry", "hf_camel_chemistry", 5000, 20261203),
    ):
        pqs = sorted(glob.glob(str(HF_HUB_ROOT / dname / "snapshots/**/*.parquet"), recursive=True))
        if pqs:
            tbl = pq.read_table(pqs[0], columns=["message_1", "message_2"])
            rng_c = random.Random(seed_c)
            cand = rng_c.sample(range(tbl.num_rows), min(cap * 2, tbl.num_rows))
            added_c = 0
            for i in cand:
                if added_c >= cap:
                    break
                m1 = str(tbl["message_1"][i].as_py() or "").strip()
                m2 = str(tbl["message_2"][i].as_py() or "").strip()
                if 24 <= len(m1) <= 800 and 40 <= len(m2) <= 1600:
                    _add(f"{tag}_{i:05d}", f"Scientific Problem:\n{m1}", f"Derivation:\n{m2}", "physics_chem_sci", tag)
                    added_c += 1

    sciq_added = 0
    for sf in sorted(glob.glob(str(HF_HUB_ROOT / "datasets--allenai--sciq/snapshots/**/*.parquet"), recursive=True)):
        tbl = pq.read_table(sf, columns=["question", "correct_answer", "support"])
        for i in range(tbl.num_rows):
            if sciq_added >= 4000:
                break
            q = str(tbl["question"][i].as_py() or "").strip()
            ans = str(tbl["correct_answer"][i].as_py() or "").strip()
            sup = str(tbl["support"][i].as_py() or "").strip()
            if len(q) >= 20 and len(sup) >= 40:
                _add(f"sciq_{Path(sf).stem}_{i:05d}", f"Science Question: {q}", f"Answer: {ans}\nExplanation: {sup[:1200]}", "physics_chem_sci", "hf_sciq")
                sciq_added += 1

    arxiv_pqs = sorted(glob.glob(str(HF_HUB_ROOT / "datasets--ccdv--arxiv-summarization/snapshots/**/*.parquet"), recursive=True))
    if arxiv_pqs:
        rng_ax = random.Random(20261204)
        added_ax = 0
        for af in arxiv_pqs:
            if added_ax >= 2500:
                break
            tbl = pq.read_table(af, columns=["article", "abstract"])
            cand = rng_ax.sample(range(tbl.num_rows), min(4000, tbl.num_rows))
            for i in cand:
                if added_ax >= 2500:
                    break
                art = re.sub(r"\s+", " ", str(tbl["article"][i].as_py() or "")).strip()[:1000]
                ab = re.sub(r"\s+", " ", str(tbl["abstract"][i].as_py() or "")).strip()[:900]
                if len(art) >= 120 and len(ab) >= 80:
                    _add(f"arxiv_{Path(af).stem}_{i:05d}", f"Paper Excerpt:\n{art}", f"Abstract:\n{ab}", "physics_chem_sci", "hf_arxiv_sum")
                    added_ax += 1

    # ------------------------------------------------------------------
    # DOMAIN 5: `bio_genomics` (PubMedQA + MedMCQA + Nucleotide Transformer)
    # ------------------------------------------------------------------
    for pf in sorted(glob.glob(str(HF_HUB_ROOT / "datasets--qiaojin--PubMedQA/snapshots/**/*.parquet"), recursive=True)):
        tbl = pq.read_table(pf, columns=["question", "long_answer", "final_decision"])
        for i in range(tbl.num_rows):
            q = str(tbl["question"][i].as_py() or "").strip()
            la = str(tbl["long_answer"][i].as_py() or "").strip()
            dec = str(tbl["final_decision"][i].as_py() or "").strip()
            if len(q) >= 20 and len(la) >= 40:
                _add(f"pubmedqa_{i:04d}", f"Biomedical Question: {q}", f"Conclusion ({dec}): {la[:1300]}", "bio_genomics", "hf_pubmedqa")

    med_pqs = sorted(glob.glob(str(HF_HUB_ROOT / "datasets--openlifescienceai--medmcqa/snapshots/**/*.parquet"), recursive=True))
    if med_pqs:
        rng_m = random.Random(20261205)
        added_med = 0
        opt_cols = ("opa", "opb", "opc", "opd")
        for mf in med_pqs:
            if added_med >= 4000:
                break
            tbl = pq.read_table(mf, columns=["question", "opa", "opb", "opc", "opd", "cop", "exp", "subject_name"])
            cand = rng_m.sample(range(tbl.num_rows), min(25000, tbl.num_rows))
            for i in cand:
                if added_med >= 4000:
                    break
                cop = tbl["cop"][i].as_py()
                exp = str(tbl["exp"][i].as_py() or "").strip()
                q = str(tbl["question"][i].as_py() or "").strip()
                subj = str(tbl["subject_name"][i].as_py() or "Biology").strip()
                if cop not in (0, 1, 2, 3) or len(q) < 20 or len(exp) < 50:
                    continue
                ans = str(tbl[opt_cols[int(cop)]][i].as_py() or "").strip()
                _add(
                    f"medmcqa_{Path(mf).stem}_{i:06d}",
                    f"[{subj}] Question: {q}",
                    f"Correct Answer: {ans}\nBiological Explanation: {exp[:1200]}",
                    "bio_genomics",
                    "hf_medmcqa",
                )
                added_med += 1

    nt_pqs = sorted(
        glob.glob(
            str(HF_HUB_ROOT / "datasets--InstaDeepAI--nucleotide_transformer_downstream_tasks_revised/snapshots/**/*.parquet"),
            recursive=True,
        )
    )
    if nt_pqs:
        rng_nt = random.Random(20261206)
        added_nt = 0
        for ntf in nt_pqs:
            if added_nt >= 3000:
                break
            tbl = pq.read_table(ntf, columns=["sequence", "name", "label", "task"])
            cand = rng_nt.sample(range(tbl.num_rows), min(6000, tbl.num_rows))
            for i in cand:
                if added_nt >= 3000:
                    break
                seq = str(tbl["sequence"][i].as_py() or "").strip()[:320]
                task = str(tbl["task"][i].as_py() or "").strip()
                lbl = str(tbl["label"][i].as_py() or "").strip()
                nm = str(tbl["name"][i].as_py() or "").strip()
                if len(seq) >= 40 and task:
                    _add(
                        f"nt_genomics_{Path(ntf).stem}_{i:05d}",
                        f"Genomic Assay ({task}) | Locus: {nm}\nDNA Sequence: {seq}",
                        f"Functional Annotation: task={task}, regulatory_label={lbl} ({'positive_element' if lbl != '0' else 'background_element'})",
                        "bio_genomics",
                        "hf_nucleotide_transformer",
                    )
                    added_nt += 1

    # ------------------------------------------------------------------
    # DOMAIN 6: `code_security` (Python-25k + CodeAlpaca + CyberNative DPO + MBPP + HumanEval + KernelBench + HiveMind)
    # ------------------------------------------------------------------
    py25k_pqs = sorted(glob.glob(str(HF_HUB_ROOT / "datasets--flytech--python-codes-25k/snapshots/**/*.parquet"), recursive=True))
    if py25k_pqs:
        tbl = pq.read_table(py25k_pqs[0], columns=["instruction", "input", "output"])
        rng_p = random.Random(20261207)
        cand = rng_p.sample(range(tbl.num_rows), min(24000, tbl.num_rows))
        added_py = 0
        for i in cand:
            if added_py >= 8000:
                break
            inst = str(tbl["instruction"][i].as_py() or "").strip()
            inp = str(tbl["input"][i].as_py() or "").strip()
            code = _strip_code_fence(str(tbl["output"][i].as_py() or ""))
            if len(inst) < 16 or not (24 <= len(code) <= 1400):
                continue
            try:
                ast.parse(code)
            except SyntaxError:
                continue
            spec = f"# Task: {inst}" + (f"\n# Input: {inp}" if inp else "")
            _add(f"py25k_{i:06d}", spec, code, "code_security", "hf_python_codes_25k")
            added_py += 1

    ca_pqs = sorted(glob.glob(str(HF_HUB_ROOT / "datasets--HuggingFaceH4--CodeAlpaca_20K/snapshots/**/*.parquet"), recursive=True))
    if ca_pqs:
        rng_ca = random.Random(20261208)
        added_ca = 0
        for caf in ca_pqs:
            if added_ca >= 4000:
                break
            tbl = pq.read_table(caf, columns=["prompt", "completion"])
            cand = rng_ca.sample(range(tbl.num_rows), min(8000, tbl.num_rows))
            for i in cand:
                if added_ca >= 4000:
                    break
                pr = str(tbl["prompt"][i].as_py() or "").strip()
                comp = _strip_code_fence(str(tbl["completion"][i].as_py() or ""))
                if 20 <= len(pr) <= 700 and 24 <= len(comp) <= 1400:
                    _add(f"codealpaca_{Path(caf).stem}_{i:05d}", f"# Code Prompt:\n{pr}", comp, "code_security", "hf_codealpaca_20k")
                    added_ca += 1

    dpo_pqs = sorted(
        glob.glob(str(HF_HUB_ROOT / "datasets--CyberNative--Code_Vulnerability_Security_DPO/snapshots/**/*.parquet"), recursive=True)
    )
    if dpo_pqs:
        tbl = pq.read_table(dpo_pqs[0], columns=["lang", "vulnerability", "question", "chosen", "rejected"])
        for i in range(min(tbl.num_rows, 3500)):
            lang = str(tbl["lang"][i].as_py() or "").strip()
            vuln = str(tbl["vulnerability"][i].as_py() or "").strip()
            q = str(tbl["question"][i].as_py() or "").strip()
            chosen = _strip_code_fence(str(tbl["chosen"][i].as_py() or ""))
            rejected = _strip_code_fence(str(tbl["rejected"][i].as_py() or ""))
            if len(q) < 20 or len(chosen) < 24 or len(rejected) < 24 or chosen == rejected:
                continue
            va = f"# Secure Coding Task ({lang}):\n{q}"
            _add(
                f"sec_dpo_{i:05d}",
                va,
                chosen[:1350],
                "code_security",
                "hf_code_security_dpo",
                rejected_trap=rejected[:1350],
            )
            sec_traps_raw.append(
                {
                    "item_id": f"sec_dpo_{i:05d}",
                    "sig": va,
                    "valid": chosen[:1350],
                    "trap": rejected[:1350],
                    "vulnerability": vuln[:200],
                    "lang": lang,
                    "sig_sha256": hashlib.sha256(re.sub(r"\s+", " ", va).strip().encode("utf-8")).hexdigest(),
                }
            )

    for mf in sorted(glob.glob(str(HF_HUB_ROOT / "datasets--google-research-datasets--mbpp/snapshots/*/*/*.parquet"))):
        try:
            tbl = pq.read_table(mf)
        except Exception:
            continue
        if "text" not in tbl.column_names or "code" not in tbl.column_names:
            continue
        for i in range(tbl.num_rows):
            txt = str(tbl["text"][i].as_py() or "").strip()
            code = str(tbl["code"][i].as_py() or "").strip()
            if len(txt) >= 16 and len(code) >= 24:
                try:
                    ast.parse(code)
                except SyntaxError:
                    continue
                _add(f"mbpp_{Path(mf).stem}_{i:04d}", f"# MBPP: {txt}", code, "code_security", "hf_mbpp")

    for hf_path in sorted(glob.glob(str(HF_HUB_ROOT / "datasets--openai--openai_humaneval/snapshots/**/*.parquet"), recursive=True)):
        tbl = pq.read_table(hf_path, columns=["task_id", "prompt", "canonical_solution"])
        for i in range(tbl.num_rows):
            pr = str(tbl["prompt"][i].as_py() or "").strip()
            sol = str(tbl["canonical_solution"][i].as_py() or "").strip()
            if len(pr) >= 24 and len(sol) >= 16:
                _add(f"humaneval_{i:04d}", pr, sol, "code_security", "hf_humaneval")

    for kf in sorted(glob.glob(str(HF_HUB_ROOT / "datasets--ScalingIntelligence--KernelBench/snapshots/**/*.parquet"), recursive=True)):
        tbl = pq.read_table(kf, columns=["code", "level", "name", "problem_id"])
        for i in range(tbl.num_rows):
            code = str(tbl["code"][i].as_py() or "").strip()
            nm = str(tbl["name"][i].as_py() or "").strip()
            lvl = str(tbl["level"][i].as_py() or "").strip()
            if len(code) >= 60:
                lines = code.splitlines()
                split_at = max(3, len(lines) // 3)
                _add(
                    f"kernelbench_L{lvl}_{i:04d}",
                    f"# KernelBench Level {lvl}: {nm}\n" + "\n".join(lines[:split_at]),
                    "\n".join(lines[split_at:])[:1400],
                    "code_security",
                    "hf_kernelbench",
                )

    for r in harvest_ast_verified_hivemind_python_pairs(max_pairs=800):
        _add(r["item_id"], r["view_a"], r["view_b"], "code_security", r["source"])

    # Strict global SHA-256 deduplication on normalized view_a across ALL 6 domains
    deduped: list[dict[str, Any]] = []
    counts_by_source: dict[str, int] = {}
    seen_sha: set[str] = set()
    for r in raw_records:
        norm_key = re.sub(r"\s+", " ", r["view_a"]).strip()
        h = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()
        if h in seen_sha:
            continue
        seen_sha.add(h)
        r["sig_sha256"] = h
        deduped.append(r)
        counts_by_source[r["source"]] = counts_by_source.get(r["source"], 0) + 1

    # Atomically cache corpus and security traps to Disk 2
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_c = cache_path.with_suffix(".jsonl.tmp")
    with open(tmp_c, "w", encoding="utf-8") as fh:
        for r in deduped:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_c, cache_path)

    tmp_s = sec_traps_cache_path.with_suffix(".json.tmp")
    tmp_s.write_text(json.dumps(sec_traps_raw, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_s, sec_traps_cache_path)

    return deduped, sec_traps_raw, counts_by_source


# ---------------------------------------------------------------------------
# Multi-Backbone Wrapping & Shared-Input Exact SVD P_0 Calibration
# ---------------------------------------------------------------------------


def wrap_backbone_projected_lora(
    model: nn.Module,
    *,
    adapt_layers: Sequence[int],
    target_kind: str,
    lora_rank: int = LORA_RANK,
    lora_alpha: float = LORA_ALPHA,
) -> dict[str, ProjectedLoRALinear]:
    """Attach ProjectedLoRALinear adapters to frozen Qwen3-0.6B or Qwen2.5-1.5B layers.

    For `target_kind == "o_down"` (Qwen3-0.6B, d_in=2048/3072): wraps `self_attn.o_proj` & `mlp.down_proj`.
    For `target_kind == "o_gate_up"` (Qwen2.5-1.5B, d_in=1536): wraps `self_attn.o_proj`, `mlp.gate_proj`,
    and `mlp.up_proj` — all have `in_features = 1536`, keeping exact multi-layer `P_0` under 115 MiB total!
    """
    lora_modules: dict[str, ProjectedLoRALinear] = {}
    for layer_idx in adapt_layers:
        blk = model.model.layers[int(layer_idx)]
        o_wrap = ProjectedLoRALinear(blk.self_attn.o_proj, r=lora_rank, alpha=lora_alpha)
        blk.self_attn.o_proj = o_wrap
        lora_modules[f"layers.{layer_idx}.o_proj"] = o_wrap
        if target_kind == "o_down":
            d_wrap = ProjectedLoRALinear(blk.mlp.down_proj, r=lora_rank, alpha=lora_alpha)
            blk.mlp.down_proj = d_wrap
            lora_modules[f"layers.{layer_idx}.down_proj"] = d_wrap
        elif target_kind == "o_gate_up":
            g_wrap = ProjectedLoRALinear(blk.mlp.gate_proj, r=lora_rank, alpha=lora_alpha)
            u_wrap = ProjectedLoRALinear(blk.mlp.up_proj, r=lora_rank, alpha=lora_alpha)
            blk.mlp.gate_proj = g_wrap
            blk.mlp.up_proj = u_wrap
            lora_modules[f"layers.{layer_idx}.gate_proj"] = g_wrap
            lora_modules[f"layers.{layer_idx}.up_proj"] = u_wrap
        else:
            raise ValueError(f"Unsupported target_kind={target_kind!r}")
    return lora_modules


@torch.no_grad()
def calibrate_shared_p0_on_wikitext(
    model: nn.Module,
    tokenizer: Any,
    d0_texts: Sequence[str],
    lora_modules: dict[str, ProjectedLoRALinear],
    *,
    eval_batch_size: int = 4,
    variance_threshold: float = P0_VARIANCE_THRESHOLD,
    max_k_ratio: float = P0_MAX_K_RATIO,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    """Compute exact SVD null-space projectors `P_0 = I - V_0^T V_0` on D_0 (sharing Gram matrices for gate/up pairs)."""
    for mod in lora_modules.values():
        mod.active = False

    # Map modules that share exact identical inputs (e.g., `layers.X.up_proj` shares input with `layers.X.gate_proj`)
    canonical_for: dict[str, str] = {}
    for name in lora_modules:
        if name.endswith(".up_proj"):
            sibling = name.replace(".up_proj", ".gate_proj")
            if sibling in lora_modules:
                canonical_for[name] = sibling
                continue
        canonical_for[name] = name

    unique_names = sorted(set(canonical_for.values()))
    grams: dict[str, torch.Tensor] = {
        name: torch.zeros((lora_modules[name].in_features, lora_modules[name].in_features), device="cuda", dtype=torch.float64)
        for name in unique_names
    }
    tok_counts: dict[str, int] = {name: 0 for name in unique_names}

    hooks = []
    for name in unique_names:
        def _make_hook(n: str):
            def _hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                x = inputs[0]
                xf = x.detach().reshape(-1, x.shape[-1]).to(torch.float64)
                grams[n].add_(xf.T @ xf)
                tok_counts[n] += int(xf.shape[0])
            return _hook
        hooks.append(lora_modules[name].register_forward_pre_hook(_make_hook(name)))

    model.eval()
    for start in range(0, len(d0_texts), eval_batch_size):
        batch_txt = list(d0_texts[start : start + eval_batch_size])
        enc = tokenizer(
            batch_txt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
        ).to("cuda")
        model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        del enc

    for h in hooks:
        h.remove()

    p0_unique: dict[str, torch.Tensor] = {}
    v0_unique: dict[str, torch.Tensor] = {}
    stats_unique: dict[str, dict[str, Any]] = {}

    for name in unique_names:
        g_mat = grams[name]
        d_in = int(g_mat.shape[0])
        g_sym = 0.5 * (g_mat + g_mat.T)
        evals, evecs = torch.linalg.eigh(g_sym)
        evals = torch.clamp(evals.flip(0), min=0.0)
        evecs = evecs.flip(1)
        total_var = float(evals.sum().item())
        cum = torch.cumsum(evals, dim=0) / max(total_var, 1e-12)
        k_req = int((cum < variance_threshold).sum().item()) + 1
        k_cap = max(1, int(math.floor(d_in * max_k_ratio)))
        k = min(k_req, k_cap, d_in - 1)
        explained = float(cum[k - 1].item())
        v0 = evecs[:, :k].T.contiguous()
        p0 = torch.eye(d_in, device="cuda", dtype=torch.float64) - (v0.T @ v0)
        p0 = 0.5 * (p0 + p0.T)
        p0_unique[name] = p0.to(torch.float32).contiguous()
        v0_unique[name] = v0.to(torch.float32).contiguous()
        stats_unique[name] = {
            "d_in": d_in,
            "k_protected": k,
            "nullspace_dim": d_in - k,
            "explained_variance_ratio": round(explained, 6),
            "calibration_tokens": tok_counts[name],
        }

    del grams
    torch.cuda.empty_cache()

    p0_map = {name: p0_unique[canonical_for[name]] for name in lora_modules}
    v0_map = {name: v0_unique[canonical_for[name]] for name in lora_modules}
    stats = {name: dict(stats_unique[canonical_for[name]]) for name in lora_modules}
    return p0_map, v0_map, stats


# ---------------------------------------------------------------------------
# Evaluation Helpers (6 Domains + 2 Disjoint Prose + 2 Trap Benchmarks)
# ---------------------------------------------------------------------------


def format_run6_pair(view_a: str, view_b: str, domain: str) -> str:
    if domain in ("lean4_mathlib", "lean4_frontier"):
        sep = "\n" if view_b.lstrip().startswith(":=") else "\n:= "
        return f"{view_a}{sep}{view_b}"
    return f"{view_a}\n\n{view_b}"


@torch.no_grad()
def eval_nll_per_item(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    batch_size: int = 4,
    max_length: int = MAX_SEQ_LEN,
) -> dict[str, list[float]]:
    model.eval()
    per_open: list[float] = []
    per_mid: list[float] = []
    per_close: list[float] = []
    per_full: list[float] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        enc = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length
        ).to("cuda")
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        out = model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        logits = model.lm_head(out.last_hidden_state)[:, :-1, :].float()
        targets = ids[:, 1:]
        tgt_mask = mask[:, 1:].float()
        tok_nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").reshape(
            targets.shape
        )
        for i in range(ids.size(0)):
            valid_len = int(tgt_mask[i].sum().item())
            if valid_len < 3:
                v = float(tok_nll[i, : max(1, valid_len)].mean().item())
                per_open.append(v)
                per_mid.append(v)
                per_close.append(v)
                per_full.append(v)
                continue
            row = tok_nll[i, :valid_len]
            t1 = max(1, valid_len // 3)
            t2 = max(t1 + 1, (2 * valid_len) // 3)
            per_open.append(float(row[:t1].mean().item()))
            per_mid.append(float(row[t1:t2].mean().item()))
            per_close.append(float(row[t2:].mean().item()))
            per_full.append(float(row.mean().item()))
        del out, logits, tok_nll, targets, tgt_mask, ids, mask, enc
    torch.cuda.empty_cache()
    return {"opening": per_open, "mid_row": per_mid, "closing": per_close, "full": per_full}


@torch.no_grad()
def encode_mean_pool(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    batch_size: int = 8,
    max_length: int = VIEW_SEQ_LEN,
) -> torch.Tensor:
    model.eval()
    chunks: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        enc = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length
        ).to("cuda")
        out = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        z = masked_mean_pool(out.last_hidden_state, enc["attention_mask"])
        chunks.append(z.cpu())
        del out, z, enc
    torch.cuda.empty_cache()
    return torch.cat(chunks, dim=0)


def eval_retrieval_metrics(
    query_sigs: Sequence[str],
    target_docs: Sequence[str],
    z_ctx: torch.Tensor,
    z_tgt: torch.Tensor,
    predictor: Any,
) -> dict[str, dict[str, float]]:
    n = len(query_sigs)
    with torch.no_grad():
        if isinstance(predictor, HybridRidgeMLPPredictor):
            pred = predictor(z_ctx.to(predictor.w_ridge.dtype)).float()
        else:
            pred = F.normalize(
                z_ctx.to(predictor.w1.dtype) @ predictor.w1.T + predictor.b1.unsqueeze(0),
                p=2.0,
                dim=-1,
            ).float()
        tgt_u = F.normalize(z_tgt.float(), p=2.0, dim=-1)
        lat_sim = (pred @ tgt_u.T).numpy()

    q_sets = [_extract_identifiers(q) for q in query_sigs]
    t_sets = [_extract_identifiers(t) for t in target_docs]
    lex_sim = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        qi = q_sets[i]
        denom = float(max(1, len(qi)))
        for j in range(n):
            lex_sim[i, j] = len(qi & t_sets[j]) / denom
    hyb_50 = 0.50 * lat_sim + 0.50 * lex_sim

    def _m(mat: np.ndarray) -> dict[str, float]:
        ranks = [int(np.where(np.argsort(-mat[i]) == i)[0][0]) + 1 for i in range(n)]
        return {
            "recall_at_1": round(sum(1 for r in ranks if r <= 1) / float(n), 4),
            "recall_at_5": round(sum(1 for r in ranks if r <= 5) / float(n), 4),
            "recall_at_10": round(sum(1 for r in ranks if r <= 10) / float(n), 4),
            "mrr": round(sum(1.0 / float(r) for r in ranks) / float(n), 4),
        }

    return {
        "pure_latent": _m(lat_sim),
        "lexical_only": _m(lex_sim),
        "hybrid_50lat_50lex": _m(hyb_50),
    }


def eval_trap_benchmark(
    model: nn.Module,
    tokenizer: Any,
    predictor: Any,
    val_traps: Sequence[tuple[str, str, str, str]],
    test_traps: Sequence[tuple[str, str, str, str]],
    *,
    enc_bs: int = 8,
) -> dict[str, Any]:
    def _score(tlist: Sequence[tuple[str, str, str, str]]) -> tuple[list[float], list[float], dict[str, tuple[list[float], list[float]]]]:
        zc = encode_mean_pool(model, tokenizer, [t[0] for t in tlist], batch_size=enc_bs)
        zv = encode_mean_pool(model, tokenizer, [t[1] for t in tlist], batch_size=enc_bs)
        zt = encode_mean_pool(model, tokenizer, [t[2] for t in tlist], batch_size=enc_bs)
        with torch.no_grad():
            pr = F.normalize(
                zc.to(predictor.w1.dtype) @ predictor.w1.T + predictor.b1.unsqueeze(0), p=2.0, dim=-1
            ).float()
            ev = ((pr - F.normalize(zv.float(), p=2.0, dim=-1)) ** 2).sum(dim=-1).numpy().tolist()
            et = ((pr - F.normalize(zt.float(), p=2.0, dim=-1)) ** 2).sum(dim=-1).numpy().tolist()
        by_t: dict[str, tuple[list[float], list[float]]] = {}
        for i, (_, _, _, tt) in enumerate(tlist):
            by_t.setdefault(tt, ([], []))
            by_t[tt][0].append(float(et[i]))
            by_t[tt][1].append(float(ev[i]))
        return [float(x) for x in et], [float(x) for x in ev], by_t

    if not val_traps or not test_traps:
        return {"test_auroc": 0.5, "test_acc": 0.5, "auroc_by_type": {}}
    v_trp, v_val, _ = _score(val_traps)
    cands = sorted(set(v_trp + v_val))
    best_th = float(np.median(cands))
    best_acc = -1.0
    for th in cands:
        acc = (sum(1 for x in v_trp if x >= th) + sum(1 for x in v_val if x < th)) / float(len(v_trp) + len(v_val))
        if acc > best_acc:
            best_acc, best_th = acc, float(th)
    t_trp, t_val, t_by = _score(test_traps)
    return {
        "val_tuned_threshold": round(best_th, 5),
        "test_auroc": compute_auroc(t_trp, t_val),
        "test_acc": round(
            (sum(1 for x in t_trp if x >= best_th) + sum(1 for x in t_val if x < best_th))
            / float(len(t_trp) + len(t_val)),
            4,
        ),
        "energy_ratio": round(float(np.mean(t_trp) / max(float(np.mean(t_val)), 1e-8)), 4),
        "auroc_by_type": {tt: compute_auroc(tp, vp) for tt, (tp, vp) in sorted(t_by.items())},
    }


def evaluate_model_snapshot(
    *,
    model: nn.Module,
    tokenizer: Any,
    eval_banks: dict[str, list[dict[str, Any]]],
    eval_lean4_256: Sequence[dict[str, Any]],
    eval_lean4_alpha_256: Sequence[str],
    pred_fit_lean4: Sequence[dict[str, Any]],
    pred_fit_code: Sequence[dict[str, Any]],
    d0_texts: Sequence[str],
    d_wiki_test: Sequence[str],
    d_lambada: Sequence[str],
    lean_val_traps: Sequence[tuple[str, str, str, str]],
    lean_test_traps: Sequence[tuple[str, str, str, str]],
    sec_val_traps: Sequence[tuple[str, str, str, str]],
    sec_test_traps: Sequence[tuple[str, str, str, str]],
    base_raw_nll: dict[str, dict[str, list[float]]] | None,
    eval_bs: int = 4,
    fit_hybrid_for_ckpt: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, list[float]]], HybridRidgeMLPPredictor | None]:
    """Comprehensive evaluation across all 6 domains, 2 disjoint prose sets, retrieval, RankMe, and 2 trap suites."""
    raw_nll: dict[str, dict[str, list[float]]] = {}
    for dom, items in eval_banks.items():
        txts = [format_run6_pair(r["view_a"], r["view_b"], r["domain"]) for r in items]
        raw_nll[dom] = eval_nll_per_item(model, tokenizer, txts, batch_size=eval_bs)

    raw_nll["prose_d0"] = eval_nll_per_item(model, tokenizer, d0_texts, batch_size=eval_bs)
    raw_nll["prose_wiki_test"] = eval_nll_per_item(model, tokenizer, d_wiki_test, batch_size=eval_bs)
    if d_lambada:
        raw_nll["prose_lambada"] = eval_nll_per_item(model, tokenizer, d_lambada, batch_size=eval_bs)

    enc_bs = max(4, eval_bs * 2)
    z_fit_ctx = encode_mean_pool(model, tokenizer, [r["view_a"] for r in pred_fit_lean4], batch_size=enc_bs)
    z_fit_tgt = encode_mean_pool(model, tokenizer, [r["view_b"] for r in pred_fit_lean4], batch_size=enc_bs)
    pred_lean = fit_frozen_jepa_predictor_closed_form(z_fit_ctx, z_fit_tgt, ridge_lambda=1e-2)
    hybrid_ckpt = (
        fit_hybrid_ridge_mlp_predictor(z_fit_ctx, z_fit_tgt, ridge_lambda=1e-2, mlp_steps=80, mlp_lr=2e-3)
        if fit_hybrid_for_ckpt
        else None
    )

    z_ev_ctx = encode_mean_pool(model, tokenizer, [r["view_a"] for r in eval_lean4_256], batch_size=enc_bs)
    z_ev_alpha = encode_mean_pool(model, tokenizer, list(eval_lean4_alpha_256), batch_size=enc_bs)
    z_ev_tgt = encode_mean_pool(model, tokenizer, [r["view_b"] for r in eval_lean4_256], batch_size=enc_bs)
    iso = measure_rankme_and_cosine_isotropy(z_ev_ctx)
    ret_verb = eval_retrieval_metrics(
        [r["view_a"] for r in eval_lean4_256], [r["view_b"] for r in eval_lean4_256], z_ev_ctx, z_ev_tgt, pred_lean
    )
    ret_alpha = eval_retrieval_metrics(
        eval_lean4_alpha_256, [r["view_b"] for r in eval_lean4_256], z_ev_alpha, z_ev_tgt, pred_lean
    )

    lean_traps_res = eval_trap_benchmark(model, tokenizer, pred_lean, lean_val_traps, lean_test_traps, enc_bs=enc_bs)

    # Fit uniform train-split predictor on code/security pairs for the authentic Code-Security DPO Trap Benchmark
    if pred_fit_code and sec_val_traps and sec_test_traps:
        zc_code = encode_mean_pool(model, tokenizer, [r["view_a"] for r in pred_fit_code], batch_size=enc_bs)
        zt_code = encode_mean_pool(model, tokenizer, [r["view_b"] for r in pred_fit_code], batch_size=enc_bs)
        pred_code = fit_frozen_jepa_predictor_closed_form(zc_code, zt_code, ridge_lambda=1e-2)
        sec_traps_res = eval_trap_benchmark(model, tokenizer, pred_code, sec_val_traps, sec_test_traps, enc_bs=enc_bs)
    else:
        sec_traps_res = {"test_auroc": 0.5, "test_acc": 0.5, "auroc_by_type": {}}

    summary: dict[str, Any] = {
        "nll_abs_by_domain": {
            dom: {
                "full": round(float(np.mean(raw_nll[dom]["full"])), 5),
                "opening": round(float(np.mean(raw_nll[dom]["opening"])), 5),
                "mid_row": round(float(np.mean(raw_nll[dom]["mid_row"])), 5),
                "closing": round(float(np.mean(raw_nll[dom]["closing"])), 5),
            }
            for dom in eval_banks
        },
        "prose_nll_abs": {
            k: round(float(np.mean(raw_nll[k]["full"])), 5)
            for k in ("prose_d0", "prose_wiki_test", "prose_lambada")
            if k in raw_nll
        },
        "rankme": round(float(iso.rankme), 3),
        "rankme_normalized": round(float(iso.normalized_rankme), 4),
        "retrieval_verbatim_256": ret_verb,
        "retrieval_alpha_renamed_256": ret_alpha,
        "lean4_semantic_traps_40": lean_traps_res,
        "code_security_dpo_traps_40": sec_traps_res,
    }

    if base_raw_nll is not None:
        gains: dict[str, Any] = {}
        for dom in eval_banks:
            g_full = [b - a for b, a in zip(base_raw_nll[dom]["full"], raw_nll[dom]["full"])]
            g_mid = [b - a for b, a in zip(base_raw_nll[dom]["mid_row"], raw_nll[dom]["mid_row"])]
            gains[dom] = {"full": bootstrap_ci_95(g_full), "mid_row": bootstrap_ci_95(g_mid)}
        summary["nll_gain_by_domain"] = gains
        summary["mean_6domain_gain_full"] = round(
            float(np.mean([gains[dom]["full"]["mean"] for dom in eval_banks])), 5
        )
        summary["mean_lean4_gain_full"] = round(
            float(
                np.mean(
                    [gains[d]["full"]["mean"] for d in ("lean4_mathlib", "lean4_frontier") if d in gains]
                )
            ),
            5,
        )
        summary["prose_drift"] = {
            k: bootstrap_ci_95([a - b for a, b in zip(raw_nll[k]["full"], base_raw_nll[k]["full"])])
            for k in ("prose_d0", "prose_wiki_test", "prose_lambada")
            if k in raw_nll and k in base_raw_nll
        }

    return summary, raw_nll, hybrid_ckpt


# ---------------------------------------------------------------------------
# Stratified Domain Sampler & Training Engine (Supports Grad Accumulation)
# ---------------------------------------------------------------------------


def build_stratified_domain_pools(
    train_records: Sequence[dict[str, Any]],
    *,
    sattolo_derange: bool = False,
    seed: int = 20261130,
) -> tuple[list[str], list[float], dict[str, list[dict[str, Any]]]]:
    pools: dict[str, list[dict[str, Any]]] = {}
    for r in train_records:
        pools.setdefault(r["domain"], []).append(r)
    if sattolo_derange:
        for dom, recs in list(pools.items()):
            if len(recs) >= 2:
                der = sattolo_derangement(recs, seed=seed + abs(hash(dom)) % 997)
                pools[dom] = [
                    {
                        "view_a": recs[i]["view_a"],
                        "view_b": der[i]["view_b"],
                        "domain": dom,
                    }
                    for i in range(len(recs))
                ]
    present = [d for d in ALL_DOMAINS if pools.get(d)]
    weights = [DOMAIN_WEIGHTS[d] for d in present]
    total_w = sum(weights)
    probs = [w / total_w for w in weights]
    return present, probs, pools


def sample_stratified_batch(
    rng: random.Random,
    domains: Sequence[str],
    probs: Sequence[float],
    pools: dict[str, list[dict[str, Any]]],
    batch_size: int,
) -> list[dict[str, Any]]:
    chosen_doms = rng.choices(domains, weights=probs, k=batch_size)
    return [pools[d][rng.randrange(len(pools[d]))] for d in chosen_doms]


def save_progress_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    payload["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def train_arm_with_milestones(
    *,
    model: nn.Module,
    tokenizer: Any,
    lora_modules: dict[str, ProjectedLoRALinear],
    p0_map: dict[str, torch.Tensor],
    v0_map: dict[str, torch.Tensor],
    backbone_name: str,
    arm_name: str,
    objective: str,
    use_p0: bool,
    seed: int,
    total_steps: int,
    eval_every: int,
    lr: float,
    micro_batch_size: int,
    grad_accum: int,
    train_records: Sequence[dict[str, Any]],
    eval_banks: dict[str, list[dict[str, Any]]],
    eval_lean4_256: Sequence[dict[str, Any]],
    eval_lean4_alpha_256: Sequence[str],
    pred_fit_lean4: Sequence[dict[str, Any]],
    pred_fit_code: Sequence[dict[str, Any]],
    d0_texts: Sequence[str],
    d_wiki_test: Sequence[str],
    d_lambada: Sequence[str],
    lean_val_traps: Sequence[tuple[str, str, str, str]],
    lean_test_traps: Sequence[tuple[str, str, str, str]],
    sec_val_traps: Sequence[tuple[str, str, str, str]],
    sec_test_traps: Sequence[tuple[str, str, str, str]],
    base_raw_nll: dict[str, dict[str, list[float]]],
    eval_bs: int = 4,
    save_checkpoint_path: Path | None = None,
    init_checkpoint_path: Path | None = None,
    progress_state: dict[str, Any] | None = None,
    progress_key: str | None = None,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    active_mods: list[tuple[str, ProjectedLoRALinear]] = []
    for m_idx, (name, mod) in enumerate(lora_modules.items()):
        mod.active = True
        mod.reset_lora(seed=seed * 37 + m_idx * 13)
        mod.P0 = p0_map[name] if use_p0 else None
        if use_p0:
            mod.project_nullspace_()
        active_mods.append((name, mod))

    # Optional warm-start from an earlier flagship checkpoint (Stage 6E multi-epoch continuation)
    loaded_ckpt: dict[str, Any] | None = None
    if init_checkpoint_path is not None and init_checkpoint_path.is_file():
        loaded_ckpt = torch.load(init_checkpoint_path, map_location="cpu", weights_only=False)
        lora_sd = loaded_ckpt.get("lora_state_dict") or {}
        with torch.no_grad():
            for name, mod in active_mods:
                if name in lora_sd:
                    mod.lora_A.data.copy_(lora_sd[name]["lora_A"].to(mod.lora_A.device, dtype=mod.lora_A.dtype))
                    mod.lora_B.data.copy_(lora_sd[name]["lora_B"].to(mod.lora_B.device, dtype=mod.lora_B.dtype))
                    if use_p0:
                        mod.project_nullspace_()

    trainable_params: list[nn.Parameter] = []
    for _, mod in active_mods:
        trainable_params.extend([mod.lora_A, mod.lora_B])

    d_model = int(model.config.hidden_size)
    train_predictor: ResidualMLPPredictor | None = None
    ema_state: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if objective == "jepa_infonce_stp_trap":
        train_predictor = ResidualMLPPredictor(dim=d_model, hidden=min(768, d_model)).to("cuda")
        if loaded_ckpt is not None and loaded_ckpt.get("train_predictor_state") is not None:
            try:
                train_predictor.load_state_dict(loaded_ckpt["train_predictor_state"])
            except Exception:
                pass
        trainable_params.extend(list(train_predictor.parameters()))
        ema_state = {
            name: (mod.lora_A.detach().clone(), mod.lora_B.detach().clone())
            for name, mod in active_mods
        }

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.1)

    pad_or_eos_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else -1)
    )
    jepa_spec_stp = JepaSpec(mode="stp", lam=0.15, stp_samples=2, min_segment=8, eos_id=pad_or_eos_id, seed=seed)
    jepa_spec_pairs = JepaSpec(mode="pairs", lam=0.45, stopgrad=False, seed=seed)

    domains, probs, pools = build_stratified_domain_pools(
        train_records, sattolo_derange=(objective == "sattolo"), seed=seed
    )

    ntp_trace: list[float] = []
    aux_trace: list[float] = []
    trajectory: list[dict[str, Any]] = []
    final_eval: dict[str, Any] = {}
    final_hybrid: HybridRidgeMLPPredictor | None = None
    stopped_by_deadline: bool = False
    actual_steps_completed: int = 0

    model.train()
    for step_idx in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_ntp_val = 0.0
        step_aux_val = 0.0

        for _acc in range(grad_accum):
            batch = sample_stratified_batch(rng, domains, probs, pools, micro_batch_size)
            b_va = [r["view_a"] for r in batch]
            b_vb = [r["view_b"] for r in batch]
            b_dom = [r["domain"] for r in batch]
            b_full = [format_run6_pair(a, b, d) for a, b, d in zip(b_va, b_vb, b_dom)]

            enc_full = tokenizer(
                b_full, return_tensors="pt", padding=True, truncation=True, max_length=MAX_SEQ_LEN
            ).to("cuda")
            ids = enc_full["input_ids"]
            mask = enc_full["attention_mask"]

            out_full = model.model(input_ids=ids, attention_mask=mask, use_cache=False)
            h_full = out_full.last_hidden_state
            logits = model.lm_head(h_full)[:, :-1, :].float()
            targets = ids[:, 1:].clone()
            targets[mask[:, 1:] == 0] = -100
            loss_ntp = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            loss_aux = torch.zeros((), device="cuda", dtype=torch.float32)

            if objective == "infonce":
                enc_views = tokenizer(
                    b_va + b_vb, return_tensors="pt", padding=True, truncation=True, max_length=VIEW_SEQ_LEN
                ).to("cuda")
                h_views = model.model(
                    input_ids=enc_views["input_ids"], attention_mask=enc_views["attention_mask"], use_cache=False
                ).last_hidden_state
                z_all = masked_mean_pool(h_views, enc_views["attention_mask"])
                z_a = z_all[:micro_batch_size]
                z_b = z_all[micro_batch_size:]
                p_ab = pair_term(jepa_spec_pairs, z_a, z_b, infonce=True, temperature=0.07)
                p_ba = pair_term(jepa_spec_pairs, z_b, z_a, infonce=True, temperature=0.07)
                loss_aux = 0.45 * 0.5 * (p_ab + p_ba)
                del enc_views, h_views, z_all, z_a, z_b

            elif objective == "jepa_infonce_stp_trap":
                assert train_predictor is not None
                enc_a = tokenizer(
                    b_va, return_tensors="pt", padding=True, truncation=True, max_length=VIEW_SEQ_LEN
                ).to("cuda")
                h_a = model.model(
                    input_ids=enc_a["input_ids"], attention_mask=enc_a["attention_mask"], use_cache=False
                ).last_hidden_state
                z_a = masked_mean_pool(h_a, enc_a["attention_mask"])
                pred_a = train_predictor(z_a)

                b_skel = [
                    extract_lean4_tactic_skeleton(b) if d in ("lean4_mathlib", "lean4_frontier") else b[:120]
                    for b, d in zip(b_vb, b_dom)
                ]
                # Use authentic vulnerable code trap when present, otherwise mix swapped-proof + vacuity
                b_trap: list[str] = []
                for bi, rec in enumerate(batch):
                    if rec.get("rejected_trap"):
                        b_trap.append(str(rec["rejected_trap"]))
                    elif (step_idx + bi) % 2 == 0:
                        b_trap.append(b_vb[(bi + 1) % micro_batch_size])
                    else:
                        b_trap.append("by\n  have h_zero : (0 : Nat) + 0 = 0 := rfl\n  exact True.intro")

                saved_online = {}
                with torch.no_grad():
                    for name, mod in active_mods:
                        saved_online[name] = (mod.lora_A.data.clone(), mod.lora_B.data.clone())
                        mod.lora_A.data.copy_(ema_state[name][0])
                        mod.lora_B.data.copy_(ema_state[name][1])
                    enc_tgt_all = tokenizer(
                        b_vb + b_skel + b_trap,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=VIEW_SEQ_LEN,
                    ).to("cuda")
                    h_tgt_all = model.model(
                        input_ids=enc_tgt_all["input_ids"],
                        attention_mask=enc_tgt_all["attention_mask"],
                        use_cache=False,
                    ).last_hidden_state
                    z_tgt_all = masked_mean_pool(h_tgt_all, enc_tgt_all["attention_mask"])
                    z_b_u = F.normalize(z_tgt_all[:micro_batch_size].detach(), p=2.0, dim=-1)
                    z_skel_u = F.normalize(z_tgt_all[micro_batch_size : 2 * micro_batch_size].detach(), p=2.0, dim=-1)
                    z_trap_u = F.normalize(z_tgt_all[2 * micro_batch_size :].detach(), p=2.0, dim=-1)
                    for name, mod in active_mods:
                        mod.lora_A.data.copy_(saved_online[name][0])
                        mod.lora_B.data.copy_(saved_online[name][1])
                    del enc_tgt_all, h_tgt_all, z_tgt_all, saved_online

                logits_nce = (pred_a @ z_b_u.T) / 0.07
                labels_nce = torch.arange(micro_batch_size, device="cuda")
                loss_nce = 0.5 * (F.cross_entropy(logits_nce, labels_nce) + F.cross_entropy(logits_nce.T, labels_nce))
                loss_inv = (1.0 - (pred_a * z_b_u).sum(dim=-1)).mean()
                loss_skel = (1.0 - (pred_a * z_skel_u).sum(dim=-1)).mean()
                loss_trap, _ = compute_epistemic_trap_margin_loss(pred_a, z_b_u, z_trap_u, margin=0.35)
                loss_aux = 0.35 * loss_nce + 0.30 * loss_inv + 0.15 * loss_skel + 0.35 * loss_trap
                stp_l, _ = stp_term(jepa_spec_stp, h_full.float(), ids, step=step_idx)
                if stp_l is not None:
                    loss_aux = loss_aux + 0.15 * stp_l
                del enc_a, h_a, z_a, pred_a, z_b_u, z_skel_u, z_trap_u

            scaled_loss = (loss_ntp + loss_aux) / float(grad_accum)
            scaled_loss.backward()
            step_ntp_val += float(loss_ntp.detach().item()) / float(grad_accum)
            step_aux_val += float(loss_aux.detach().item()) / float(grad_accum)
            del out_full, h_full, logits, targets, loss_ntp, loss_aux, scaled_loss, enc_full, ids, mask

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        scheduler.step()

        if use_p0:
            for _, mod in active_mods:
                mod.project_nullspace_()

        if ema_state:
            tau_ema = 0.988
            with torch.no_grad():
                for name, mod in active_mods:
                    ema_a, ema_b = ema_state[name]
                    ema_a.mul_(tau_ema).add_(mod.lora_A.data, alpha=1.0 - tau_ema)
                    ema_b.mul_(tau_ema).add_(mod.lora_B.data, alpha=1.0 - tau_ema)

        ntp_trace.append(step_ntp_val)
        aux_trace.append(step_aux_val)
        actual_steps_completed = step_idx

        hit_deadline = (
            deadline_monotonic is not None and time.monotonic() >= deadline_monotonic and step_idx >= 50
        )

        if step_idx % 100 == 0:
            vinfo = check_vram_guard(f"{arm_name}_step{step_idx}")
            if step_idx % 200 == 0 or step_idx == total_steps or hit_deadline:
                print(
                    f"    [{arm_name}] step {step_idx}/{total_steps} | ntp={step_ntp_val:.4f} aux={step_aux_val:.4f} | "
                    f"freeVRAM={vinfo['free_vram_mib']:.0f}MiB ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )

        if step_idx % eval_every == 0 or step_idx == total_steps or hit_deadline:
            is_last = (step_idx == total_steps) or hit_deadline
            stopped_by_deadline = hit_deadline
            torch.cuda.empty_cache()
            snap, _, hyb = evaluate_model_snapshot(
                model=model,
                tokenizer=tokenizer,
                eval_banks=eval_banks,
                eval_lean4_256=eval_lean4_256,
                eval_lean4_alpha_256=eval_lean4_alpha_256,
                pred_fit_lean4=pred_fit_lean4,
                pred_fit_code=pred_fit_code,
                d0_texts=d0_texts,
                d_wiki_test=d_wiki_test,
                d_lambada=d_lambada,
                lean_val_traps=lean_val_traps,
                lean_test_traps=lean_test_traps,
                sec_val_traps=sec_val_traps,
                sec_test_traps=sec_test_traps,
                base_raw_nll=base_raw_nll,
                eval_bs=eval_bs,
                fit_hybrid_for_ckpt=(is_last and save_checkpoint_path is not None),
            )
            snap["step"] = step_idx
            snap["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            trajectory.append(snap)
            final_eval = snap
            if hyb is not None:
                final_hybrid = hyb

            wd = snap["prose_drift"]["prose_wiki_test"]["mean"]
            ld = snap["prose_drift"].get("prose_lambada", {}).get("mean", 0.0)
            print(
                f"  ==> [{arm_name} @ step {step_idx}] LeanGain={snap['mean_lean4_gain_full']:+.4f} | "
                f"6DomMean={snap['mean_6domain_gain_full']:+.4f} | WikiTest={wd:+.4f} | Lambada={ld:+.4f} | "
                f"RankMe={snap['rankme']:.1f} | AlphaR1/R5={snap['retrieval_alpha_renamed_256']['pure_latent']['recall_at_1']*100:.1f}%/"
                f"{snap['retrieval_alpha_renamed_256']['pure_latent']['recall_at_5']*100:.1f}% | "
                f"LeanTrapAUC={snap['lean4_semantic_traps_40']['test_auroc']:.4f} | "
                f"SecDPO_AUC={snap['code_security_dpo_traps_40']['test_auroc']:.4f}",
                flush=True,
            )

            # Persist live mid-arm trajectory so the 2-hour autonomous monitor always sees intermediate metrics!
            if progress_state is not None and progress_key is not None:
                progress_state["in_progress_arm"] = {
                    "arm_name": arm_name,
                    "backbone": backbone_name,
                    "step": step_idx,
                    "total_steps": total_steps,
                    "trajectory": trajectory,
                    "stopped_by_deadline": stopped_by_deadline,
                }
                save_progress_atomic(PROGRESS_PATH, progress_state)

            # Save intermediate checkpoint if requested
            if save_checkpoint_path is not None:
                save_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                ckpt = {
                    "schema": "hivemind.jepa.run6_overnight_checkpoint/1",
                    "backbone": backbone_name,
                    "arm_name": arm_name,
                    "objective": objective,
                    "use_p0": use_p0,
                    "step": step_idx,
                    "lora_rank": LORA_RANK,
                    "lora_alpha": LORA_ALPHA,
                    "lora_state_dict": {
                        name: {"lora_A": mod.lora_A.detach().cpu(), "lora_B": mod.lora_B.detach().cpu()}
                        for name, mod in active_mods
                    },
                    "hybrid_predictor_state": final_hybrid.state_dict() if final_hybrid is not None else None,
                    "train_predictor_state": train_predictor.state_dict() if train_predictor is not None else None,
                }
                tmp_ckpt = save_checkpoint_path.with_suffix(".pt.tmp")
                torch.save(ckpt, tmp_ckpt)
                os.replace(tmp_ckpt, save_checkpoint_path)

            if is_last:
                break
            model.train()

    # Exact algebraic annihilation norm check
    max_annih = 0.0
    if use_p0:
        with torch.no_grad():
            for name, mod in active_mods:
                avt = mod.lora_A.data @ v0_map[name].T
                prod = (mod.scale * mod.lora_B.data) @ avt
                max_annih = max(max_annih, float(torch.linalg.norm(prod).item()))

    del opt, scheduler, train_predictor, ema_state
    torch.cuda.empty_cache()
    vram_end = check_vram_guard(f"{arm_name}_end")

    arm_result = {
        "backbone": backbone_name,
        "arm_name": arm_name,
        "objective": objective,
        "use_p0": use_p0,
        "seed": seed,
        "steps": actual_steps_completed,
        "target_steps": total_steps,
        "stopped_by_deadline": stopped_by_deadline,
        "effective_batch_size": micro_batch_size * grad_accum,
        "examples_seen": actual_steps_completed * micro_batch_size * grad_accum,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "vram_end": vram_end,
        "max_p0_annihilation_frob_norm": float(f"{max_annih:.3e}"),
        "final": final_eval,
        "trajectory": trajectory,
        "ntp_loss_start_end": [round(ntp_trace[0], 5), round(ntp_trace[-1], 5)] if ntp_trace else [],
        "aux_loss_start_end": [round(aux_trace[0], 5), round(aux_trace[-1], 5)] if aux_trace else [],
        "checkpoint_path": str(save_checkpoint_path) if save_checkpoint_path is not None else None,
    }

    if progress_state is not None and progress_key is not None:
        progress_state.setdefault("completed_arms", {})[progress_key] = arm_result
        progress_state["in_progress_arm"] = None
        save_progress_atomic(PROGRESS_PATH, progress_state)

    return arm_result


# ---------------------------------------------------------------------------
# Main Overnight Orchestrator (Stage 6A -> Stage 6B -> Stage 6C)
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 6: Overnight Multi-Corpus & Multi-Scale JEPA-LeanLM Trainer on T4")
    parser.add_argument("--corpus-only", action="store_true", help="Harvest/cache the 6-domain corpus on CPU and exit.")
    parser.add_argument("--rebuild-corpus", action="store_true", help="Force re-harvesting the corpus cache.")
    parser.add_argument("--max-hours", type=float, default=9.5, help="Hard wall-clock budget in hours (graceful save & exit).")
    parser.add_argument("--skip-6a", action="store_true", help="Skip Stage 6A (Qwen3-0.6B 3,000-step curriculum).")
    parser.add_argument("--skip-6b", action="store_true", help="Skip Stage 6B (Qwen2.5-Coder-1.5B 2-seed factorial).")
    parser.add_argument("--skip-6c", action="store_true", help="Skip Stage 6C (Qwen2.5-Coder-1.5B 2,400-step flagship).")
    parser.add_argument("--skip-6d", action="store_true", help="Skip Stage 6D (Qwen2.5-1.5B Base vs Instruct comparison).")
    parser.add_argument("--skip-6e", action="store_true", help="Skip Stage 6E (Deep overnight multi-epoch continuation waves).")
    args = parser.parse_args()

    t_global = time.perf_counter()
    deadline_monotonic = time.monotonic() + max(0.25, float(args.max_hours)) * 3600.0
    print(
        f"=== [Run 6] Overnight Multi-Corpus & Multi-Scale JEPA-LeanLM Training Campaign "
        f"(budget={args.max_hours:.2f}h) ===",
        flush=True,
    )

    def _budget_remaining_s() -> float:
        return deadline_monotonic - time.monotonic()

    # 1. Harvest/load massive 6-domain corpus + dual disjoint English prose sets
    t_h = time.perf_counter()
    all_records, sec_traps_raw, counts_by_source = harvest_run6_massive_corpus(force_rebuild=args.rebuild_corpus)
    d0_texts, d_wiki_test, wiki_meta = load_wikitext2_disjoint_prose(n_d0=128, n_eval=128)
    d_lambada, lambada_meta = load_lambada_prose_eval(n_eval=128)

    # Deterministic SHA-256 disjoint split across all 6 domains
    train_records: list[dict[str, Any]] = []
    eval_pools: dict[str, list[dict[str, Any]]] = {d: [] for d in ALL_DOMAINS}
    val_lean4: list[dict[str, Any]] = []
    domain_counts: dict[str, int] = {}

    for r in all_records:
        dom = r["domain"]
        domain_counts[dom] = domain_counts.get(dom, 0) + 1
        sp = assign_deterministic_split(r["sig_sha256"], eval_fraction=0.06, holdout_fraction=0.02, seed=20261130)
        if sp == "eval" and dom in eval_pools:
            eval_pools[dom].append(r)
        elif sp == "holdout" and dom in ("lean4_mathlib", "lean4_frontier"):
            val_lean4.append(r)
        else:
            train_records.append(r)

    rng_s = random.Random(20261130)
    for dom in eval_pools:
        rng_s.shuffle(eval_pools[dom])
    rng_s.shuffle(val_lean4)

    eval_banks: dict[str, list[dict[str, Any]]] = {
        "lean4_mathlib": eval_pools["lean4_mathlib"][:128],
        "lean4_frontier": eval_pools["lean4_frontier"][:128],
        "math_reasoning": eval_pools["math_reasoning"][:96],
        "physics_chem_sci": eval_pools["physics_chem_sci"][:96],
        "bio_genomics": eval_pools["bio_genomics"][:96],
        "code_security": eval_pools["code_security"][:96],
    }
    eval_lean4_256 = eval_banks["lean4_mathlib"] + eval_banks["lean4_frontier"]
    eval_lean4_alpha_256 = [alpha_rename_lean4_signature(r["view_a"], i) for i, r in enumerate(eval_lean4_256)]

    # Predictor fit sets strictly from train split
    train_lean4 = [r for r in train_records if r["domain"] in ("lean4_mathlib", "lean4_frontier")]
    train_code = [r for r in train_records if r["domain"] == "code_security"]
    rng_s.shuffle(train_lean4)
    rng_s.shuffle(train_code)
    pred_fit_lean4 = train_lean4[:512]
    pred_fit_code = train_code[:384]

    # Build Lean 4 40-trap val/test suites (zero syntax bypasses!)
    lean_donors = [{**r, "domain": "lean4_proof"} for r in train_lean4[512:2500]]
    lean_val_traps = build_realistic_semantic_traps(val_lean4[:64], lean_donors[:1000], count=40, seed=20261130)
    lean_test_traps = build_realistic_semantic_traps(eval_lean4_256[180:220], lean_donors[1000:], count=40, seed=20261201)

    # Build Authentic Code-Security DPO 40-trap val/test suites strictly from non-train SHA-256 items
    train_sha_set = {r["sig_sha256"] for r in train_records}
    heldout_sec = [t for t in sec_traps_raw if t["sig_sha256"] not in train_sha_set]
    rng_s.shuffle(heldout_sec)
    sec_val_traps = [
        (t["sig"], t["valid"], t["trap"], f"real_cve_{t['lang'][:12]}") for t in heldout_sec[:40]
    ]
    sec_test_traps = [
        (t["sig"], t["valid"], t["trap"], f"real_cve_{t['lang'][:12]}") for t in heldout_sec[40:80]
    ]

    print(
        f"Corpus ready in {time.perf_counter()-t_h:.1f}s | total_dedup={len(all_records):,} | "
        f"train={len(train_records):,} | domains={domain_counts} | "
        f"Wiki(D0/Test)={len(d0_texts)}/{len(d_wiki_test)} | Lambada={len(d_lambada)} | "
        f"SecDPO_heldout_traps={len(sec_val_traps)}+{len(sec_test_traps)}",
        flush=True,
    )
    if args.corpus_only:
        print("Sources breakdown:", json.dumps(dict(sorted(counts_by_source.items())), indent=2), flush=True)
        return 0

    # 2. Initialize GPU & load persistent resume state
    evict_local_ollama_if_loaded()
    vram_init = check_vram_guard("run6_init")
    print(f"Initial Tesla T4 GPU state: {vram_init}", flush=True)

    progress_state: dict[str, Any] = {}
    if PROGRESS_PATH.is_file():
        try:
            loaded = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
            if int(loaded.get("total_deduplicated_pairs", -1)) == len(all_records):
                progress_state = loaded
                print(
                    f"[Resume] Loaded compatible Run 6 progress ({len(progress_state.get('completed_arms', {}))} completed arms).",
                    flush=True,
                )
        except (OSError, json.JSONDecodeError):
            progress_state = {}
    progress_state["total_deduplicated_pairs"] = len(all_records)
    progress_state["domain_counts"] = domain_counts
    progress_state.setdefault("completed_arms", {})
    progress_state.setdefault("base_references", {})
    progress_state.setdefault("p0_calibrations", {})

    # ------------------------------------------------------------------
    # STAGE 6A: Qwen/Qwen3-0.6B (596M) Long-Horizon 3,000-Step Curriculum
    # ------------------------------------------------------------------
    if not args.skip_6a and _budget_remaining_s() > 300:
        print(
            f"\n=== [Stage 6A] Qwen/Qwen3-0.6B (596M) Overnight {STAGE6A_STEPS}-Step Multi-Domain Curriculum "
            f"(budget left: {_budget_remaining_s()/3600:.2f}h) ===",
            flush=True,
        )
        tok06 = AutoTokenizer.from_pretrained(str(QWEN3_06B_LOCAL_DIR), local_files_only=True)
        if tok06.pad_token is None:
            tok06.pad_token = tok06.eos_token
        mod06 = AutoModelForCausalLM.from_pretrained(
            str(QWEN3_06B_LOCAL_DIR), local_files_only=True, dtype=torch.float16
        ).to("cuda")
        for p in mod06.parameters():
            p.requires_grad_(False)
        lora06 = wrap_backbone_projected_lora(mod06, adapt_layers=STAGE6A_LAYERS, target_kind="o_down")
        p0_06, v0_06, p0_stats_06 = calibrate_shared_p0_on_wikitext(mod06, tok06, d0_texts, lora06, eval_batch_size=4)
        progress_state["p0_calibrations"]["qwen3_06b"] = p0_stats_06
        print(f"Calibrated Qwen3-0.6B 4L P_0 | freeVRAM={check_vram_guard('6a_cal')['free_vram_mib']:.0f}MiB", flush=True)

        for m in lora06.values():
            m.active = False
        base06_summary, base06_raw, _ = evaluate_model_snapshot(
            model=mod06,
            tokenizer=tok06,
            eval_banks=eval_banks,
            eval_lean4_256=eval_lean4_256,
            eval_lean4_alpha_256=eval_lean4_alpha_256,
            pred_fit_lean4=pred_fit_lean4,
            pred_fit_code=pred_fit_code,
            d0_texts=d0_texts,
            d_wiki_test=d_wiki_test,
            d_lambada=d_lambada,
            lean_val_traps=lean_val_traps,
            lean_test_traps=lean_test_traps,
            sec_val_traps=sec_val_traps,
            sec_test_traps=sec_test_traps,
            base_raw_nll=None,
            eval_bs=4,
        )
        progress_state["base_references"]["qwen3_06b"] = base06_summary
        save_progress_atomic(PROGRESS_PATH, progress_state)
        print(
            f"[Base Qwen3-0.6B] Mathlib={base06_summary['nll_abs_by_domain']['lean4_mathlib']['full']:.4f} | "
            f"Frontier={base06_summary['nll_abs_by_domain']['lean4_frontier']['full']:.4f} | "
            f"WikiTest={base06_summary['prose_nll_abs']['prose_wiki_test']:.4f} | "
            f"Lambada={base06_summary['prose_nll_abs'].get('prose_lambada', 0):.4f} | "
            f"RankMe={base06_summary['rankme']:.1f} | LeanTrapAUC={base06_summary['lean4_semantic_traps_40']['test_auroc']:.4f} | "
            f"SecDPO_AUC={base06_summary['code_security_dpo_traps_40']['test_auroc']:.4f}",
            flush=True,
        )

        stage6a_specs: tuple[tuple[str, str, bool, Path | None], ...] = (
            ("Run6A_Qwen06B_NTP_Unproj_3000s", "ntp", False, None),
            ("Run6A_Qwen06B_NTP_P0_3000s", "ntp", True, DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run6a_qwen06b_ntp_p0_3000s.pt"),
            (
                "Run6A_Qwen06B_JEPA_InfoNCE_STP_Trap_P0_3000s",
                "jepa_infonce_stp_trap",
                True,
                DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run6a_qwen06b_jepa_p0_3000s.pt",
            ),
        )
        for arm_name, obj, use_p0, ckpt_p in stage6a_specs:
            if _budget_remaining_s() <= 180:
                print(f"  [Budget] Stopping Stage 6A cleanly before {arm_name}.", flush=True)
                break
            if arm_name in progress_state["completed_arms"] and (ckpt_p is None or ckpt_p.is_file()):
                print(f"  [{arm_name}] [RESUMED from Disk 2 progress]", flush=True)
                continue
            train_arm_with_milestones(
                model=mod06,
                tokenizer=tok06,
                lora_modules=lora06,
                p0_map=p0_06,
                v0_map=v0_06,
                backbone_name="Qwen/Qwen3-0.6B",
                arm_name=arm_name,
                objective=obj,
                use_p0=use_p0,
                seed=20261130,
                total_steps=STAGE6A_STEPS,
                eval_every=STAGE6A_EVAL_EVERY,
                lr=STAGE6A_LR,
                micro_batch_size=8,
                grad_accum=1,
                train_records=train_records,
                eval_banks=eval_banks,
                eval_lean4_256=eval_lean4_256,
                eval_lean4_alpha_256=eval_lean4_alpha_256,
                pred_fit_lean4=pred_fit_lean4,
                pred_fit_code=pred_fit_code,
                d0_texts=d0_texts,
                d_wiki_test=d_wiki_test,
                d_lambada=d_lambada,
                lean_val_traps=lean_val_traps,
                lean_test_traps=lean_test_traps,
                sec_val_traps=sec_val_traps,
                sec_test_traps=sec_test_traps,
                base_raw_nll=base06_raw,
                eval_bs=4,
                save_checkpoint_path=ckpt_p,
                progress_state=progress_state,
                progress_key=arm_name,
                deadline_monotonic=deadline_monotonic,
            )

        del mod06, tok06, lora06, p0_06, v0_06
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 6B, 6C & 6E: Qwen/Qwen2.5-Coder-1.5B-Instruct (1.54B)
    # ------------------------------------------------------------------
    flagship_15b_ckpt = DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run6_qwen25_15b_flagship.pt"
    if not (args.skip_6b and args.skip_6c) and _budget_remaining_s() > 300:
        print(
            f"\n=== [Stage 6B/6C] Qwen/Qwen2.5-Coder-1.5B-Instruct (1.54B) 2-Seed Factorial & 2,400-Step Flagship "
            f"(budget left: {_budget_remaining_s()/3600:.2f}h) ===",
            flush=True,
        )
        tok15 = AutoTokenizer.from_pretrained(str(QWEN25_CODER_15B_LOCAL_DIR), local_files_only=True)
        if tok15.pad_token is None:
            tok15.pad_token = tok15.eos_token
        mod15 = AutoModelForCausalLM.from_pretrained(
            str(QWEN25_CODER_15B_LOCAL_DIR), local_files_only=True, dtype=torch.float16
        ).to("cuda")
        for p in mod15.parameters():
            p.requires_grad_(False)
        lora15 = wrap_backbone_projected_lora(mod15, adapt_layers=STAGE6B_LAYERS, target_kind="o_gate_up")
        n_lora15 = sum(m.lora_A.numel() + m.lora_B.numel() for m in lora15.values())
        n_base15 = sum(p.numel() for p in mod15.parameters()) - n_lora15
        print(
            f"Loaded Qwen2.5-Coder-1.5B-Instruct: frozen={n_base15:,}, LoRA(6L o/gate/up, r={LORA_RANK})={n_lora15:,} "
            f"({100.0*n_lora15/n_base15:.3f}%) | freeVRAM={check_vram_guard('6b_load')['free_vram_mib']:.0f}MiB",
            flush=True,
        )

        p0_15, v0_15, p0_stats_15 = calibrate_shared_p0_on_wikitext(mod15, tok15, d0_texts, lora15, eval_batch_size=2)
        progress_state["p0_calibrations"]["qwen25_coder_15b"] = p0_stats_15
        print(f"Calibrated Qwen2.5-1.5B 6L shared P_0 | freeVRAM={check_vram_guard('6b_cal')['free_vram_mib']:.0f}MiB", flush=True)

        for m in lora15.values():
            m.active = False
        base15_summary, base15_raw, _ = evaluate_model_snapshot(
            model=mod15,
            tokenizer=tok15,
            eval_banks=eval_banks,
            eval_lean4_256=eval_lean4_256,
            eval_lean4_alpha_256=eval_lean4_alpha_256,
            pred_fit_lean4=pred_fit_lean4,
            pred_fit_code=pred_fit_code,
            d0_texts=d0_texts,
            d_wiki_test=d_wiki_test,
            d_lambada=d_lambada,
            lean_val_traps=lean_val_traps,
            lean_test_traps=lean_test_traps,
            sec_val_traps=sec_val_traps,
            sec_test_traps=sec_test_traps,
            base_raw_nll=None,
            eval_bs=2,
        )
        progress_state["base_references"]["qwen25_coder_15b"] = base15_summary
        save_progress_atomic(PROGRESS_PATH, progress_state)
        print(
            f"[Base Qwen2.5-Coder-1.5B] Mathlib={base15_summary['nll_abs_by_domain']['lean4_mathlib']['full']:.4f} | "
            f"Frontier={base15_summary['nll_abs_by_domain']['lean4_frontier']['full']:.4f} | "
            f"WikiTest={base15_summary['prose_nll_abs']['prose_wiki_test']:.4f} | "
            f"Lambada={base15_summary['prose_nll_abs'].get('prose_lambada', 0):.4f} | "
            f"RankMe={base15_summary['rankme']:.1f} | LeanTrapAUC={base15_summary['lean4_semantic_traps_40']['test_auroc']:.4f} | "
            f"SecDPO_AUC={base15_summary['code_security_dpo_traps_40']['test_auroc']:.4f}",
            flush=True,
        )

        if not args.skip_6b:
            stage6b_arms: tuple[tuple[str, str, bool], ...] = (
                ("NTP", "ntp", False),
                ("NTP_P0", "ntp", True),
                ("NTP_InfoNCE", "infonce", False),
                ("NTP_InfoNCE_P0", "infonce", True),
                ("JEPA_InfoNCE_STP_Trap_P0", "jepa_infonce_stp_trap", True),
                ("Sattolo_P0", "sattolo", True),
            )
            for sd in STAGE6B_SEEDS:
                for short_name, obj, use_p0 in stage6b_arms:
                    arm_name = f"Run6B_Qwen15B_{short_name}_300s_s{sd}"
                    if _budget_remaining_s() <= 180:
                        break
                    if arm_name in progress_state["completed_arms"]:
                        print(f"  [{arm_name}] [RESUMED from Disk 2 progress]", flush=True)
                        continue
                    train_arm_with_milestones(
                        model=mod15,
                        tokenizer=tok15,
                        lora_modules=lora15,
                        p0_map=p0_15,
                        v0_map=v0_15,
                        backbone_name="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                        arm_name=arm_name,
                        objective=obj,
                        use_p0=use_p0,
                        seed=sd,
                        total_steps=STAGE6B_FACTORIAL_STEPS,
                        eval_every=STAGE6B_FACTORIAL_STEPS,
                        lr=STAGE6B_LR,
                        micro_batch_size=4,
                        grad_accum=2,
                        train_records=train_records,
                        eval_banks=eval_banks,
                        eval_lean4_256=eval_lean4_256,
                        eval_lean4_alpha_256=eval_lean4_alpha_256,
                        pred_fit_lean4=pred_fit_lean4,
                        pred_fit_code=pred_fit_code,
                        d0_texts=d0_texts,
                        d_wiki_test=d_wiki_test,
                        d_lambada=d_lambada,
                        lean_val_traps=lean_val_traps,
                        lean_test_traps=lean_test_traps,
                        sec_val_traps=sec_val_traps,
                        sec_test_traps=sec_test_traps,
                        base_raw_nll=base15_raw,
                        eval_bs=2,
                        progress_state=progress_state,
                        progress_key=arm_name,
                        deadline_monotonic=deadline_monotonic,
                    )

        if not args.skip_6c and _budget_remaining_s() > 300:
            stage6c_specs: tuple[tuple[str, str, bool, Path | None], ...] = (
                ("Run6C_Flagship_Qwen15B_NTP_Unproj_2400s", "ntp", False, None),
                (
                    "Run6C_Flagship_Qwen15B_NTP_P0_2400s",
                    "ntp",
                    True,
                    DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run6_qwen25_15b_ntp_p0.pt",
                ),
                (
                    "Run6C_Flagship_Qwen15B_JEPA_InfoNCE_STP_Trap_P0_2400s",
                    "jepa_infonce_stp_trap",
                    True,
                    flagship_15b_ckpt,
                ),
            )
            for arm_name, obj, use_p0, ckpt_p in stage6c_specs:
                if _budget_remaining_s() <= 180:
                    break
                if arm_name in progress_state["completed_arms"] and (ckpt_p is None or ckpt_p.is_file()):
                    print(f"  [{arm_name}] [RESUMED from Disk 2 progress]", flush=True)
                    continue
                train_arm_with_milestones(
                    model=mod15,
                    tokenizer=tok15,
                    lora_modules=lora15,
                    p0_map=p0_15,
                    v0_map=v0_15,
                    backbone_name="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                    arm_name=arm_name,
                    objective=obj,
                    use_p0=use_p0,
                    seed=20261130,
                    total_steps=STAGE6C_FLAGSHIP_STEPS,
                    eval_every=STAGE6C_EVAL_EVERY,
                    lr=STAGE6C_LR,
                    micro_batch_size=4,
                    grad_accum=2,
                    train_records=train_records,
                    eval_banks=eval_banks,
                    eval_lean4_256=eval_lean4_256,
                    eval_lean4_alpha_256=eval_lean4_alpha_256,
                    pred_fit_lean4=pred_fit_lean4,
                    pred_fit_code=pred_fit_code,
                    d0_texts=d0_texts,
                    d_wiki_test=d_wiki_test,
                    d_lambada=d_lambada,
                    lean_val_traps=lean_val_traps,
                    lean_test_traps=lean_test_traps,
                    sec_val_traps=sec_val_traps,
                    sec_test_traps=sec_test_traps,
                    base_raw_nll=base15_raw,
                    eval_bs=2,
                    save_checkpoint_path=ckpt_p,
                    progress_state=progress_state,
                    progress_key=arm_name,
                    deadline_monotonic=deadline_monotonic,
                )

        del mod15, tok15, lora15, p0_15, v0_15
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 6D: Qwen/Qwen2.5-1.5B (Base 1.54B) Base-vs-Instruct Comparison
    # ------------------------------------------------------------------
    if not args.skip_6d and QWEN25_BASE_15B_LOCAL_DIR.is_dir() and _budget_remaining_s() > 300:
        print(
            f"\n=== [Stage 6D] Qwen/Qwen2.5-1.5B (Base 1.54B) Base-vs-Instruct Controlled Comparison "
            f"(budget left: {_budget_remaining_s()/3600:.2f}h) ===",
            flush=True,
        )
        tok15b = AutoTokenizer.from_pretrained(str(QWEN25_BASE_15B_LOCAL_DIR), local_files_only=True)
        if tok15b.pad_token is None:
            tok15b.pad_token = tok15b.eos_token
        mod15b = AutoModelForCausalLM.from_pretrained(
            str(QWEN25_BASE_15B_LOCAL_DIR), local_files_only=True, dtype=torch.float16
        ).to("cuda")
        for p in mod15b.parameters():
            p.requires_grad_(False)
        lora15b = wrap_backbone_projected_lora(mod15b, adapt_layers=STAGE6B_LAYERS, target_kind="o_gate_up")
        p0_15b, v0_15b, p0_stats_15b = calibrate_shared_p0_on_wikitext(mod15b, tok15b, d0_texts, lora15b, eval_batch_size=2)
        progress_state["p0_calibrations"]["qwen25_base_15b"] = p0_stats_15b

        for m in lora15b.values():
            m.active = False
        base15b_summary, base15b_raw, _ = evaluate_model_snapshot(
            model=mod15b,
            tokenizer=tok15b,
            eval_banks=eval_banks,
            eval_lean4_256=eval_lean4_256,
            eval_lean4_alpha_256=eval_lean4_alpha_256,
            pred_fit_lean4=pred_fit_lean4,
            pred_fit_code=pred_fit_code,
            d0_texts=d0_texts,
            d_wiki_test=d_wiki_test,
            d_lambada=d_lambada,
            lean_val_traps=lean_val_traps,
            lean_test_traps=lean_test_traps,
            sec_val_traps=sec_val_traps,
            sec_test_traps=sec_test_traps,
            base_raw_nll=None,
            eval_bs=2,
        )
        progress_state["base_references"]["qwen25_base_15b"] = base15b_summary
        save_progress_atomic(PROGRESS_PATH, progress_state)
        print(
            f"[Base Qwen2.5-1.5B-Base] Mathlib={base15b_summary['nll_abs_by_domain']['lean4_mathlib']['full']:.4f} | "
            f"Frontier={base15b_summary['nll_abs_by_domain']['lean4_frontier']['full']:.4f} | "
            f"WikiTest={base15b_summary['prose_nll_abs']['prose_wiki_test']:.4f} | "
            f"Lambada={base15b_summary['prose_nll_abs'].get('prose_lambada', 0):.4f} | "
            f"RankMe={base15b_summary['rankme']:.1f}",
            flush=True,
        )

        stage6d_specs: tuple[tuple[str, str, bool, int, int, Path | None], ...] = (
            ("Run6D_Qwen15B_Base_NTP_300s", "ntp", False, STAGE6D_FACTORIAL_STEPS, STAGE6D_FACTORIAL_STEPS, None),
            ("Run6D_Qwen15B_Base_NTP_P0_300s", "ntp", True, STAGE6D_FACTORIAL_STEPS, STAGE6D_FACTORIAL_STEPS, None),
            ("Run6D_Qwen15B_Base_InfoNCE_300s", "infonce", False, STAGE6D_FACTORIAL_STEPS, STAGE6D_FACTORIAL_STEPS, None),
            ("Run6D_Qwen15B_Base_InfoNCE_P0_300s", "infonce", True, STAGE6D_FACTORIAL_STEPS, STAGE6D_FACTORIAL_STEPS, None),
            ("Run6D_Qwen15B_Base_JEPA_P0_300s", "jepa_infonce_stp_trap", True, STAGE6D_FACTORIAL_STEPS, STAGE6D_FACTORIAL_STEPS, None),
            ("Run6D_Qwen15B_Base_NTP_Unproj_1600s", "ntp", False, STAGE6D_FLAGSHIP_STEPS, STAGE6D_EVAL_EVERY, None),
            (
                "Run6D_Qwen15B_Base_JEPA_P0_1600s",
                "jepa_infonce_stp_trap",
                True,
                STAGE6D_FLAGSHIP_STEPS,
                STAGE6D_EVAL_EVERY,
                DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run6d_qwen25_base_15b_jepa_p0.pt",
            ),
        )
        for arm_name, obj, use_p0, n_steps, ev_every, ckpt_p in stage6d_specs:
            if _budget_remaining_s() <= 180:
                break
            if arm_name in progress_state["completed_arms"] and (ckpt_p is None or ckpt_p.is_file()):
                print(f"  [{arm_name}] [RESUMED from Disk 2 progress]", flush=True)
                continue
            train_arm_with_milestones(
                model=mod15b,
                tokenizer=tok15b,
                lora_modules=lora15b,
                p0_map=p0_15b,
                v0_map=v0_15b,
                backbone_name="Qwen/Qwen2.5-1.5B",
                arm_name=arm_name,
                objective=obj,
                use_p0=use_p0,
                seed=20261130,
                total_steps=n_steps,
                eval_every=ev_every,
                lr=STAGE6D_LR,
                micro_batch_size=4,
                grad_accum=2,
                train_records=train_records,
                eval_banks=eval_banks,
                eval_lean4_256=eval_lean4_256,
                eval_lean4_alpha_256=eval_lean4_alpha_256,
                pred_fit_lean4=pred_fit_lean4,
                pred_fit_code=pred_fit_code,
                d0_texts=d0_texts,
                d_wiki_test=d_wiki_test,
                d_lambada=d_lambada,
                lean_val_traps=lean_val_traps,
                lean_test_traps=lean_test_traps,
                sec_val_traps=sec_val_traps,
                sec_test_traps=sec_test_traps,
                base_raw_nll=base15b_raw,
                eval_bs=2,
                save_checkpoint_path=ckpt_p,
                progress_state=progress_state,
                progress_key=arm_name,
                deadline_monotonic=deadline_monotonic,
            )

        del mod15b, tok15b, lora15b, p0_15b, v0_15b
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 6E: Deep Overnight Multi-Epoch Continuation on Qwen2.5-Coder-1.5B-Instruct
    # ------------------------------------------------------------------
    if not args.skip_6e and _budget_remaining_s() > 420:
        print(
            f"\n=== [Stage 6E] Deep Multi-Epoch Overnight Continuation on Qwen2.5-Coder-1.5B-Instruct "
            f"(budget left: {_budget_remaining_s()/3600:.2f}h) ===",
            flush=True,
        )
        tok15e = AutoTokenizer.from_pretrained(str(QWEN25_CODER_15B_LOCAL_DIR), local_files_only=True)
        if tok15e.pad_token is None:
            tok15e.pad_token = tok15e.eos_token
        mod15e = AutoModelForCausalLM.from_pretrained(
            str(QWEN25_CODER_15B_LOCAL_DIR), local_files_only=True, dtype=torch.float16
        ).to("cuda")
        for p in mod15e.parameters():
            p.requires_grad_(False)
        lora15e = wrap_backbone_projected_lora(mod15e, adapt_layers=STAGE6B_LAYERS, target_kind="o_gate_up")
        p0_15e, v0_15e, _ = calibrate_shared_p0_on_wikitext(mod15e, tok15e, d0_texts, lora15e, eval_batch_size=2)
        for m in lora15e.values():
            m.active = False
        _, base15e_raw, _ = evaluate_model_snapshot(
            model=mod15e,
            tokenizer=tok15e,
            eval_banks=eval_banks,
            eval_lean4_256=eval_lean4_256,
            eval_lean4_alpha_256=eval_lean4_alpha_256,
            pred_fit_lean4=pred_fit_lean4,
            pred_fit_code=pred_fit_code,
            d0_texts=d0_texts,
            d_wiki_test=d_wiki_test,
            d_lambada=d_lambada,
            lean_val_traps=lean_val_traps,
            lean_test_traps=lean_test_traps,
            sec_val_traps=sec_val_traps,
            sec_test_traps=sec_test_traps,
            base_raw_nll=None,
            eval_bs=2,
        )

        prev_ckpt = flagship_15b_ckpt if flagship_15b_ckpt.is_file() else None
        for wave_idx in range(1, STAGE6E_MAX_WAVES + 1):
            if _budget_remaining_s() <= 300:
                print(f"  [Budget] Wall-clock budget reached after {wave_idx - 1} continuation wave(s).", flush=True)
                break
            wave_name = f"Run6E_Qwen15B_JEPA_P0_DeepWave{wave_idx:02d}_800s"
            wave_ckpt = DEFAULT_DISK2_OUTPUT_DIR / f"jepa_leanlm_run6e_qwen25_15b_wave{wave_idx:02d}.pt"
            if wave_name in progress_state["completed_arms"] and wave_ckpt.is_file():
                prev_ckpt = wave_ckpt
                print(f"  [{wave_name}] [RESUMED from Disk 2 progress]", flush=True)
                continue
            wave_lr = max(3e-5, STAGE6E_WAVE_LR * (0.85 ** (wave_idx - 1)))
            train_arm_with_milestones(
                model=mod15e,
                tokenizer=tok15e,
                lora_modules=lora15e,
                p0_map=p0_15e,
                v0_map=v0_15e,
                backbone_name="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                arm_name=wave_name,
                objective="jepa_infonce_stp_trap",
                use_p0=True,
                seed=20261200 + wave_idx * 17,
                total_steps=STAGE6E_WAVE_STEPS,
                eval_every=STAGE6E_EVAL_EVERY,
                lr=wave_lr,
                micro_batch_size=4,
                grad_accum=2,
                train_records=train_records,
                eval_banks=eval_banks,
                eval_lean4_256=eval_lean4_256,
                eval_lean4_alpha_256=eval_lean4_alpha_256,
                pred_fit_lean4=pred_fit_lean4,
                pred_fit_code=pred_fit_code,
                d0_texts=d0_texts,
                d_wiki_test=d_wiki_test,
                d_lambada=d_lambada,
                lean_val_traps=lean_val_traps,
                lean_test_traps=lean_test_traps,
                sec_val_traps=sec_val_traps,
                sec_test_traps=sec_test_traps,
                base_raw_nll=base15e_raw,
                eval_bs=2,
                save_checkpoint_path=wave_ckpt,
                init_checkpoint_path=prev_ckpt,
                progress_state=progress_state,
                progress_key=wave_name,
                deadline_monotonic=deadline_monotonic,
            )
            if wave_ckpt.is_file():
                prev_ckpt = wave_ckpt

        del mod15e, tok15e, lora15e, p0_15e, v0_15e
        gc.collect()
        torch.cuda.empty_cache()

    vram_final = check_vram_guard("run6_final")
    total_elapsed = round(time.perf_counter() - t_global, 2)

    receipt: dict[str, Any] = {
        "schema": "hivemind.jepa.run6_overnight_multicorpus_multiscale_receipt/1",
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_seconds": total_elapsed,
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_floor_mib": TESLA_T4_FREE_VRAM_FLOOR_MIB,
            "vram_init": vram_init,
            "vram_final": vram_final,
        },
        "corpus_summary": {
            "total_deduplicated_pairs": len(all_records),
            "train_pairs": len(train_records),
            "counts_by_domain": domain_counts,
            "counts_by_source": dict(sorted(counts_by_source.items())),
            "eval_bank_sizes": {k: len(v) for k, v in eval_banks.items()},
            "wikitext2_prose": wiki_meta,
            "lambada_prose": lambada_meta,
            "code_security_dpo_traps_heldout": len(sec_val_traps) + len(sec_test_traps),
            "domain_sampling_weights": DOMAIN_WEIGHTS,
        },
        "p0_calibrations": progress_state.get("p0_calibrations", {}),
        "base_references": progress_state.get("base_references", {}),
        "completed_arms": progress_state.get("completed_arms", {}),
    }
    receipt["receipt_sha256"] = compute_payload_sha256(receipt)

    REPO_RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload_str = json.dumps(receipt, indent=2, sort_keys=True)
    DISK2_RECEIPT_PATH.write_text(payload_str, encoding="utf-8")
    REPO_RECEIPT_PATH.write_text(payload_str, encoding="utf-8")

    print(
        f"\n=== [Run 6 OVERNIGHT COMPLETE] elapsed={total_elapsed:.1f}s | pairs={len(all_records):,} | "
        f"arms={len(receipt['completed_arms'])} | receipt_sha256={receipt['receipt_sha256']} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
