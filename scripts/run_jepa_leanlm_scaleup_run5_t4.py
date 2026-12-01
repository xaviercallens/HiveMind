#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Run 5: Large-Scale Subword LLM (Qwen3-0.6B, 596M) + 20,000+ Multi-Domain Corpus Study on Tesla T4.

Directly scales Run 4 (2.32M byte-level, 1,512 pairs) by >250x in model parameters and >13x in data:
  1. Backbone: Locally cached pre-trained `Qwen/Qwen3-0.6B` (596,049,920 params, 28 layers, d=1024,
     V=151,936) with rank-32 LoRA adapters on top-4 blocks `layers[24..27]` (`self_attn.o_proj` +
     `mlp.down_proj`, 917,504 trainable parameters = 0.154%) plus a single-layer `L27-only` depth control.
  2. Multi-Domain Corpus (~20,000+ strictly SHA-256 deduplicated pairs):
       - Lean 4 formal math & physics (~14,000+ zero-sorry pairs from Disk-2 15 corpora + public
         scientific repositories: anthropics-flt, openai-navierstokes, openai-math, physlib, tnlean,
         atlas-lean, alpoge-rh, kontorovich-pnt, robin1984-rh, lean-slt, lean-quantum, DualScaleSimulator,
         Agora-K3-DarkMatter, MechanicaFluidorum, HiveMindSpec).
       - `hoskinson-center/proofnet` (formal math natural <-> formal pairs).
       - `AI-MO/NuminaMath-CoT` (3,000 competition math problem <-> solution pairs).
       - AST-verified Python code (`flytech/python-codes-25k`, `google-research-datasets/mbpp`,
         and `HiveMind/src/` internal functions, ~3,500 AST-checked pairs).
  3. Real Disjoint English Prose (`Salesforce/wikitext` `wikitext-2-raw-v1`):
       - Calibration D_0: 96 paragraphs from `validation` split (~14k tokens) for exact SVD P_0.
       - Held-out prose D_prose_eval: 96 strictly disjoint paragraphs from `test` split (D_prose_eval ∩ D_0 = ∅).
  4. Controlled 5x2 Factorial + L27 Depth Control (3 seeds x 11 trained arms + frozen Base):
       - Objectives: {NTP, NTP+STP, NTP+InfoNCE, NTP+VICReg+Trap, Sattolo S} x {Unproj, +P_0},
         plus `NTP+P0_L27_only` to empirically quantify multi-layer P_0 propagation vs single-layer exactness.
       - Retrieval Ablation on N=256 held-out Lean 4 theorems:
           * Bank A (Verbatim): Pure Latent vs Lexical-Only vs Hybrid.
           * Bank B (Alpha-Renamed / Identifier-Anonymized): breaks lexical shortcuts to isolate pure latent semantics.
       - Non-Trivial 40-Trap Semantic Benchmark (separate 40-item val threshold split + 40-item test split):
           * Axis 2 Type-I Semantic Drift (14), Axis 3 Type-II Vacuity (13), and
             Axis 4 Type-III Authentic Swapped-Proof Hard Negatives (13, zero synthetic comments!).
  5. Phase 3 Flagship Long-Horizon Multi-Domain Training (600 steps = 4,800 examples each):
       - Compares `Flagship_NTP_Unproj_600s` vs `Flagship_JEPA_InfoNCE_VICReg_P0_600s` on full corpus
         and saves the reusable Qwen3-0.6B LoRA + Hybrid predictor checkpoint to Disk 2.
  6. Hard VRAM Headroom Guard: enforces >= 4,300 MiB free VRAM on Tesla T4 throughout execution.
"""

from __future__ import annotations

import ast
import copy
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

from hivemind.jepa.jepa_leanlm_server import (  # noqa: E402
    _extract_identifiers,
    harvest_user_and_frontier_lean4_index,
)
from hivemind.jepa.jepa_leanlm_v2_optimizer import (  # noqa: E402
    HybridRidgeMLPPredictor,
    compute_epistemic_trap_margin_loss,
    compute_vicreg_rankme_loss,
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

# ---------------------------------------------------------------------------
# Constants & Local Offline Paths
# ---------------------------------------------------------------------------

QWEN3_06B_LOCAL_DIR = Path(
    "/home/callensxavier_gmail_com/.cache/huggingface/hub/"
    "models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
)
HF_HUB_ROOT = Path("/home/callensxavier_gmail_com/.cache/huggingface/hub")
PRIVATE_EXCLUSION_TOKENS = (
    "veridial",
    "veridials",
    "sundial",
    "optimal_energy",
    "optimal energy",
    "optimal_universality",
    "optimalenergy",
)

SEEDS: tuple[int, ...] = (20261129, 20261130, 20261201)
ADAPT_LAYERS: tuple[int, ...] = (24, 25, 26, 27)
LORA_RANK: int = 32
LORA_ALPHA: float = 64.0
MAX_SEQ_LEN: int = 192
VIEW_SEQ_LEN: int = 96
FACTORIAL_STEPS: int = 100
FLAGSHIP_STEPS: int = 600
BATCH_SIZE: int = 8
EVAL_BATCH_SIZE: int = 4
LR_FACTORIAL: float = 3e-4
LR_FLAGSHIP: float = 2.5e-4
P0_VARIANCE_THRESHOLD: float = 0.95
P0_MAX_K_RATIO: float = 0.85

FACTORIAL_ARMS: tuple[tuple[str, str, bool, tuple[int, ...]], ...] = (
    ("NTP", "ntp", False, ADAPT_LAYERS),
    ("NTP+P0", "ntp", True, ADAPT_LAYERS),
    ("NTP+P0_L27_only", "ntp", True, (27,)),
    ("NTP+STP", "stp", False, ADAPT_LAYERS),
    ("NTP+STP+P0", "stp", True, ADAPT_LAYERS),
    ("NTP+InfoNCE", "infonce", False, ADAPT_LAYERS),
    ("NTP+InfoNCE+P0", "infonce", True, ADAPT_LAYERS),
    ("NTP+VICReg+Trap", "vicreg_trap", False, ADAPT_LAYERS),
    ("NTP+VICReg+Trap+P0", "vicreg_trap", True, ADAPT_LAYERS),
    ("S_unproj", "sattolo", False, ADAPT_LAYERS),
    ("S+P0", "sattolo", True, ADAPT_LAYERS),
)

_LEAN_KEEP_IDENTS = frozenset(
    {
        "theorem", "lemma", "def", "structure", "class", "instance", "where", "by", "let", "have",
        "in", "fun", "match", "with", "if", "then", "else", "forall", "exists", "Prop", "Type",
        "Sort", "Nat", "Int", "Real", "Rat", "Complex", "Bool", "String", "Char", "Fin", "List",
        "Array", "Set", "Finset", "Fintype", "Filter", "Measure", "Option", "Prod", "Sum", "Unit",
        "True", "False", "And", "Or", "Not", "Iff", "Eq", "Ne", "LE", "LT", "GE", "GT", "Add",
        "Mul", "Sub", "Div", "Neg", "Inv", "Pow", "Ring", "Field", "Group", "Monoid", "Module",
        "MetricSpace", "TopologicalSpace", "NormedSpace", "LinearMap", "Continuous", "Differentiable",
        "Measurable", "Integrable", "Tendsto", "Eventually", "Prime", "ZMod", "Polynomial", "Matrix",
        "noncomputable", "private", "protected", "public", "scoped", "open", "namespace", "section",
    }
)


def _is_public_clean(text: str) -> bool:
    low = text.lower()
    return not any(tok in low for tok in PRIVATE_EXCLUSION_TOKENS)


def check_vram_guard(stage: str, *, floor_mib: float = TESLA_T4_FREE_VRAM_FLOOR_MIB) -> dict[str, float]:
    free_b, total_b = torch.cuda.mem_get_info()
    free_mib = free_b / (1024.0 * 1024.0)
    total_mib = total_b / (1024.0 * 1024.0)
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    res_mib = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
    if free_mib < floor_mib:
        raise RuntimeError(
            f"[VRAM GUARD ABORT @ {stage}] free_vram={free_mib:.1f} MiB < floor={floor_mib:.1f} MiB "
            f"(peak_alloc={peak_mib:.1f} MiB, peak_res={res_mib:.1f} MiB)"
        )
    return {
        "free_vram_mib": round(free_mib, 2),
        "total_vram_mib": round(total_mib, 2),
        "peak_alloc_mib": round(peak_mib, 2),
        "peak_reserved_mib": round(res_mib, 2),
    }


def evict_local_ollama_if_loaded() -> None:
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps({"model": "jepa-leanlm:latest", "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5.0).read()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Alpha-Renaming Utility (Breaks Lexical Shortcuts for Bank B Retrieval)
# ---------------------------------------------------------------------------

_DECL_NAME_RE = re.compile(r"\b(theorem|lemma)\s+([A-Za-z0-9_.'₀-₉]+)")
_BINDER_RE = re.compile(r"[\(\{\[]\s*([A-Za-z_][A-Za-z0-9_'\s]*?)\s*:")


def alpha_rename_lean4_signature(sig: str, index: int) -> str:
    """Deterministically anonymize theorem name and local binder variable names in a Lean 4 signature.

    Preserves mathematical operators, standard type names, and logical structure while stripping
    surface identifier shortcuts shared verbatim with the target proof body.
    """
    out = _DECL_NAME_RE.sub(lambda m: f"{m.group(1)} thm_anon_{index:04d}", sig, count=1)
    # Collect local binder identifiers
    rename_map: dict[str, str] = {}
    v_idx = 0
    h_idx = 0
    for m in _BINDER_RE.finditer(out):
        names_chunk = m.group(1).strip()
        for raw_name in names_chunk.split():
            if (
                raw_name in _LEAN_KEEP_IDENTS
                or raw_name in rename_map
                or len(raw_name) == 0
                or not re.match(r"^[A-Za-z_][A-Za-z0-9_']*$", raw_name)
            ):
                continue
            if raw_name.startswith("h") or raw_name.startswith("H"):
                rename_map[raw_name] = f"hyp_{h_idx}"
                h_idx += 1
            else:
                rename_map[raw_name] = f"var_{v_idx}"
                v_idx += 1
    if not rename_map:
        return out
    # Replace whole-word occurrences longest-first
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in sorted(rename_map.keys(), key=len, reverse=True)) + r")\b"
    )
    return pattern.sub(lambda m: rename_map[m.group(1)], out)


# ---------------------------------------------------------------------------
# Multi-Domain Corpus Harvesting (~20,000+ Pairs + Disjoint WikiText-2 Prose)
# ---------------------------------------------------------------------------


def load_wikitext2_disjoint_prose(
    *, n_d0: int = 96, n_eval: int = 96
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Load strictly disjoint English Wikipedia passages from cached `Salesforce/wikitext` (wikitext-2-raw-v1)."""
    val_files = sorted(glob.glob(str(HF_HUB_ROOT / "datasets--Salesforce--wikitext/snapshots/*/*/validation-*.parquet")))
    test_files = sorted(glob.glob(str(HF_HUB_ROOT / "datasets--Salesforce--wikitext/snapshots/*/*/test-*.parquet")))
    if not val_files or not test_files:
        raise FileNotFoundError("Cached Salesforce/wikitext parquet splits not found")

    def _extract_passages(parquet_path: str, limit: int, exclude: set[str]) -> list[str]:
        tbl = pq.read_table(parquet_path, columns=["text"])
        texts = tbl.column("text").to_pylist()
        passages: list[str] = []
        buf: list[str] = []
        for raw in texts:
            s = str(raw or "").strip()
            if not s or (s.startswith("=") and s.endswith("=")):
                if buf:
                    joined = " ".join(buf).strip()
                    h = hashlib.sha256(joined.encode("utf-8")).hexdigest()
                    if 220 <= len(joined) <= 1400 and h not in exclude:
                        exclude.add(h)
                        passages.append(joined)
                        if len(passages) >= limit:
                            return passages
                    buf = []
                continue
            buf.append(s)
            if sum(len(x) for x in buf) >= 420:
                joined = " ".join(buf).strip()
                h = hashlib.sha256(joined.encode("utf-8")).hexdigest()
                if 220 <= len(joined) <= 1400 and h not in exclude:
                    exclude.add(h)
                    passages.append(joined)
                    if len(passages) >= limit:
                        return passages
                buf = []
        return passages

    seen_hashes: set[str] = set()
    d0 = _extract_passages(val_files[0], n_d0, seen_hashes)
    d0_hashes = {hashlib.sha256(x.encode("utf-8")).hexdigest() for x in d0}
    d_eval = _extract_passages(test_files[0], n_eval, seen_hashes)
    eval_hashes = {hashlib.sha256(x.encode("utf-8")).hexdigest() for x in d_eval}
    overlap = len(d0_hashes & eval_hashes)
    if overlap != 0:
        raise RuntimeError(f"WikiText-2 D_0 and D_prose_eval overlap: {overlap}")
    meta = {
        "dataset": "Salesforce/wikitext (wikitext-2-raw-v1)",
        "d0_split": "validation",
        "d0_count": len(d0),
        "d_prose_eval_split": "test",
        "d_prose_eval_count": len(d_eval),
        "hash_overlap": overlap,
    }
    return d0, d_eval, meta


def harvest_ast_verified_hivemind_python_pairs(max_pairs: int = 450) -> list[dict[str, Any]]:
    """Extract AST-verified (signature+docstring, function_body) pairs from public `HiveMind/src/`."""
    pairs: list[dict[str, Any]] = []
    src_root = ROOT / "src" / "hivemind"
    for py_path in sorted(src_root.rglob("*.py")):
        if len(pairs) >= max_pairs:
            break
        try:
            source = py_path.read_text(encoding="utf-8", errors="ignore")
            if not _is_public_clean(source):
                continue
            tree = ast.parse(source)
        except (OSError, SyntaxError):
            continue
        lines = source.splitlines()
        for node in ast.walk(tree):
            if len(pairs) >= max_pairs:
                break
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            doc = ast.get_docstring(node) or ""
            if len(doc) < 20 or not node.body:
                continue
            start_ln = max(0, node.lineno - 1)
            end_ln = getattr(node, "end_lineno", start_ln + 1)
            if end_ln - start_ln < 4 or end_ln - start_ln > 55:
                continue
            snippet = "\n".join(lines[start_ln:end_ln])
            if len(snippet) > 1600 or not _is_public_clean(snippet):
                continue
            # Split into header+docstring vs body
            first_body_node = node.body[1] if (len(node.body) >= 2 and isinstance(node.body[0], ast.Expr)) else node.body[0]
            split_ln = max(start_ln + 1, first_body_node.lineno - 1)
            spec = "\n".join(lines[start_ln:split_ln]).strip()
            body = "\n".join(lines[split_ln:end_ln]).strip()
            if len(spec) < 24 or len(body) < 24:
                continue
            pairs.append(
                {
                    "item_id": f"hivemind_py_{py_path.stem[:20]}_{node.name[:24]}_{len(pairs):04d}",
                    "view_a": spec,
                    "view_b": body,
                    "domain": "python_code",
                    "source": "hivemind_src_python",
                }
            )
    return pairs


def harvest_run5_massive_multidomain_corpus() -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Harvest ~20,000+ strictly SHA-256 deduplicated pairs across Lean 4, ProofNet, NuminaMath, and Python."""
    raw_records: list[dict[str, Any]] = []
    counts_by_source: dict[str, int] = {}

    def _add(item_id: str, view_a: str, view_b: str, domain: str, source: str) -> None:
        va = view_a.strip()
        vb = view_b.strip()
        if len(va) < 16 or len(vb) < 16 or len(va) + len(vb) > 2800:
            return
        if not (_is_public_clean(item_id) and _is_public_clean(source) and _is_public_clean(va) and _is_public_clean(vb)):
            return
        raw_records.append(
            {
                "item_id": item_id,
                "view_a": va,
                "view_b": vb,
                "domain": domain,
                "source": source,
            }
        )

    # 1A. Existing Disk-2 Lean 4 corpora (6,144 + 1,518)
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
                _add(iid, va, vb, "lean4_proof", src)

    # 1B. Live Disk-2 harvest across 15 Lean 4 frontier repositories (scales Lean 4 to ~14,000+ unique pairs)
    lean_root = DEFAULT_DISK2_LEAN_SOURCES_ROOT
    live_extractors: list[tuple[str, list[dict[str, Any]]]] = []
    if (lean_root / "anthropics-flt" / "P2M" / "Sol").is_dir():
        live_extractors.append(
            ("anthropics_flt", extract_flt_paired_records_from_disk2(lean_root / "anthropics-flt", max_pairs=3500))
        )
    if (lean_root / "openai-navierstokes" / "NavierStokes").is_dir():
        live_extractors.append(
            (
                "openai_navierstokes",
                extract_openai_pde_paired_records_from_disk2(
                    lean_root / "openai-navierstokes", subdir="NavierStokes", source_tag="openai_navierstokes", max_pairs=1500
                ),
            )
        )
    if (lean_root / "openai-navierstokes" / "Euler").is_dir():
        live_extractors.append(
            (
                "openai_euler",
                extract_openai_pde_paired_records_from_disk2(
                    lean_root / "openai-navierstokes", subdir="Euler", source_tag="openai_euler", max_pairs=1500
                ),
            )
        )
    for rel_sub, tag, cap in (
        ("openai-math/lean/OAI", "openai_math", 2500),
        ("physlib/Physlib", "physlib", 1200),
        ("tnlean/TNLean", "tnlean", 900),
        ("atlas-lean/v1", "atlas_lean", 1200),
        ("anthropics-alpoge-riemann-hypothesis/src", "anthropics_alpoge_rh", 1200),
        ("kontorovich-pnt", "kontorovich_pnt", 600),
        ("robin1984-rh", "robin1984_rh", 600),
        ("lean-stat-learning-theory/SLT", "lean_slt", 500),
        ("lean-quantum/Quantumlib", "lean_quantum", 400),
        ("openai-ten-proofs", "openai_ten_proofs", 300),
        ("openai-prime-gaps-186", "openai_prime_gaps", 300),
    ):
        p = lean_root / rel_sub
        if p.is_dir():
            live_extractors.append(
                (tag, extract_recursive_lean4_repo_pairs_from_disk2(p, source_tag=tag, max_pairs=cap))
            )

    for tag, recs in live_extractors:
        for r in recs:
            _add(
                str(r["item_id"]),
                str(r["theorem_signature"]),
                str(r["proof_term"]),
                "lean4_proof",
                str(r.get("source", tag)),
            )

    # 1C. Public scientific user repositories + HiveMindSpec.lean
    try:
        user_items = harvest_user_and_frontier_lean4_index(output_dir=DEFAULT_DISK2_OUTPUT_DIR)
        for it in user_items:
            if not _is_public_clean(it.repo_name) or not _is_public_clean(it.theorem_signature):
                continue
            _add(it.item_id, it.theorem_signature, it.proof_term, "lean4_proof", it.repo_name)
    except Exception:
        pass

    # 2. Hugging Face `hoskinson-center/proofnet` (formal math natural <-> formal)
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
                _add(f"proofnet_{Path(pf).parent.name}_{i:04d}", va, vb, "formal_math_nl", "hf_proofnet")

    # 3. Hugging Face `AI-MO/NuminaMath-CoT` (3,000 competition math pairs)
    numina_files = sorted(glob.glob(str(HF_HUB_ROOT / "datasets--AI-MO--NuminaMath-CoT/snapshots/*/*/train-*.parquet")))
    if numina_files:
        tbl = pq.read_table(numina_files[0], columns=["problem", "solution", "source"])
        n_rows = tbl.num_rows
        rng = random.Random(20261130)
        cand_indices = rng.sample(range(n_rows), min(9000, n_rows))
        added_numina = 0
        for i in cand_indices:
            if added_numina >= 3000:
                break
            prob = str(tbl["problem"][i].as_py() or "").strip()
            sol = str(tbl["solution"][i].as_py() or "").strip()
            if 30 <= len(prob) <= 700 and 40 <= len(sol) <= 1300:
                _add(f"numina_{i:06d}", f"Problem:\n{prob}", f"Solution:\n{sol}", "competition_math", "hf_numina_math_cot")
                added_numina += 1

    # 4A. Hugging Face `flytech/python-codes-25k` (2,500 AST-verified Python pairs)
    py25k_files = sorted(
        glob.glob(str(HF_HUB_ROOT / "datasets--flytech--python-codes-25k/snapshots/**/*.parquet"), recursive=True)
    )
    if py25k_files:
        tbl = pq.read_table(py25k_files[0], columns=["instruction", "input", "output"])
        rng = random.Random(20261201)
        cand_indices = rng.sample(range(tbl.num_rows), min(9000, tbl.num_rows))
        added_py = 0
        for i in cand_indices:
            if added_py >= 2500:
                break
            inst = str(tbl["instruction"][i].as_py() or "").strip()
            inp = str(tbl["input"][i].as_py() or "").strip()
            out = str(tbl["output"][i].as_py() or "").strip()
            # Strip markdown code fences if present
            code = out
            if "```python" in code:
                code = code.split("```python", 1)[1].split("```", 1)[0].strip()
            elif "```" in code:
                code = code.split("```", 1)[1].split("```", 1)[0].strip()
            if len(inst) < 16 or len(code) < 24 or len(code) > 1300:
                continue
            try:
                ast.parse(code)
            except SyntaxError:
                continue
            spec = f"# Task: {inst}" + (f"\n# Input: {inp}" if inp else "")
            _add(f"py25k_{i:06d}", spec, code, "python_code", "hf_python_codes_25k")
            added_py += 1

    # 4B. Hugging Face `google-research-datasets/mbpp` (AST-verified)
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
            if len(txt) < 16 or len(code) < 24:
                continue
            try:
                ast.parse(code)
            except SyntaxError:
                continue
            _add(f"mbpp_{Path(mf).stem}_{i:04d}", f"# MBPP: {txt}", code, "python_code", "hf_mbpp")

    # 4C. Internal AST-verified `HiveMind/src/` Python pairs
    for r in harvest_ast_verified_hivemind_python_pairs(max_pairs=450):
        _add(r["item_id"], r["view_a"], r["view_b"], r["domain"], r["source"])

    # Strict SHA-256 deduplication on normalized (view_a) across ALL sources
    deduped: list[dict[str, Any]] = []
    seen_sig_sha: set[str] = set()
    for r in raw_records:
        norm_key = re.sub(r"\s+", " ", r["view_a"]).strip()
        h = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()
        if h in seen_sig_sha:
            continue
        seen_sig_sha.add(h)
        r["sig_sha256"] = h
        deduped.append(r)
        counts_by_source[r["source"]] = counts_by_source.get(r["source"], 0) + 1

    return deduped, counts_by_source


# ---------------------------------------------------------------------------
# Projected LoRA Module (Associative (sB)(AP_0) on Qwen3-0.6B)
# ---------------------------------------------------------------------------


class ProjectedLoRALinear(nn.Module):
    """Wraps a frozen fp16 `nn.Linear` with float32 rank-r LoRA `(sB)(A @ P_0)`."""

    def __init__(self, base: nn.Linear, r: int = LORA_RANK, alpha: float = LORA_ALPHA):
        super().__init__()
        self.base = base
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        self.lora_A = nn.Parameter(
            torch.empty((self.r, self.in_features), device=base.weight.device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.r), device=base.weight.device, dtype=torch.float32)
        )
        self.reset_lora(seed=0)
        self.register_buffer("P0", None, persistent=False)
        self.active: bool = True

    def reset_lora(self, seed: int) -> None:
        g = torch.Generator(device=self.lora_A.device)
        g.manual_seed(int(seed))
        with torch.no_grad():
            bound = 1.0 / math.sqrt(float(self.in_features))
            self.lora_A.uniform_(-bound, bound, generator=g)
            self.lora_B.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.active:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def project_nullspace_(self) -> None:
        if self.P0 is not None and self.active:
            self.lora_A.data.copy_(self.lora_A.data @ self.P0)


class ResidualMLPPredictor(nn.Module):
    """Parametric context->target latent predictor f_phi used inside non-contrastive VICReg+Trap training."""

    def __init__(self, dim: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(z + self.net(z), p=2.0, dim=-1)


# ---------------------------------------------------------------------------
# Exact Per-Layer SVD Null-Space Projector Construction on WikiText-2 D_0
# ---------------------------------------------------------------------------


@torch.no_grad()
def calibrate_multilayer_p0_on_wikitext(
    model: nn.Module,
    tokenizer: Any,
    d0_texts: Sequence[str],
    lora_modules: dict[str, ProjectedLoRALinear],
    *,
    variance_threshold: float = P0_VARIANCE_THRESHOLD,
    max_k_ratio: float = P0_MAX_K_RATIO,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    """Extract input activations to each adapted module on D_0 and compute exact P_0 = I - V_0^T V_0."""
    # Temporarily disable LoRA so activations are strictly from the frozen base Qwen3-0.6B
    for mod in lora_modules.values():
        mod.active = False

    grams: dict[str, torch.Tensor] = {
        name: torch.zeros((mod.in_features, mod.in_features), device="cuda", dtype=torch.float64)
        for name, mod in lora_modules.items()
    }
    tok_counts: dict[str, int] = {name: 0 for name in lora_modules}

    hooks = []
    for name, mod in lora_modules.items():
        def _make_hook(n: str):
            def _hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                x = inputs[0]  # (B, T, d_in)
                xf = x.detach().reshape(-1, x.shape[-1]).to(torch.float64)
                grams[n].add_(xf.T @ xf)
                tok_counts[n] += int(xf.shape[0])
            return _hook
        hooks.append(mod.register_forward_pre_hook(_make_hook(name)))

    model.eval()
    for start in range(0, len(d0_texts), EVAL_BATCH_SIZE):
        batch_txt = list(d0_texts[start : start + EVAL_BATCH_SIZE])
        enc = tokenizer(
            batch_txt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
        ).to("cuda")
        model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)

    for h in hooks:
        h.remove()

    p0_map: dict[str, torch.Tensor] = {}
    v0_map: dict[str, torch.Tensor] = {}
    stats: dict[str, dict[str, Any]] = {}

    for name, g_mat in grams.items():
        d_in = int(g_mat.shape[0])
        g_sym = 0.5 * (g_mat + g_mat.T)
        evals, evecs = torch.linalg.eigh(g_sym)
        # Descending order
        evals = torch.clamp(evals.flip(0), min=0.0)
        evecs = evecs.flip(1)  # columns are eigenvectors
        total_var = float(evals.sum().item())
        cum = torch.cumsum(evals, dim=0) / max(total_var, 1e-12)
        k_req = int((cum < variance_threshold).sum().item()) + 1
        k_cap = max(1, int(math.floor(d_in * max_k_ratio)))
        k = min(k_req, k_cap, d_in - 1)
        explained = float(cum[k - 1].item())
        v0 = evecs[:, :k].T.contiguous()  # (k, d_in) float64
        p0 = torch.eye(d_in, device="cuda", dtype=torch.float64) - (v0.T @ v0)
        p0 = 0.5 * (p0 + p0.T)
        p0_f32 = p0.to(torch.float32).contiguous()
        v0_f32 = v0.to(torch.float32).contiguous()
        p0_map[name] = p0_f32
        v0_map[name] = v0_f32
        stats[name] = {
            "d_in": d_in,
            "k_protected": k,
            "nullspace_dim": d_in - k,
            "explained_variance_ratio": round(explained, 6),
            "calibration_tokens": tok_counts[name],
        }

    del grams
    torch.cuda.empty_cache()
    return p0_map, v0_map, stats


# ---------------------------------------------------------------------------
# Tokenization, Pooling, NLL Evaluation, Retrieval, and Trap Metrics
# ---------------------------------------------------------------------------


def bootstrap_ci_95(values: Sequence[float], *, n_resamples: int = 1000, seed: int = 42) -> dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    if arr.size == 1:
        v = float(arr[0])
        return {"mean": round(v, 6), "std": 0.0, "ci_low": round(v, 6), "ci_high": round(v, 6)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std(ddof=1)), 6),
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
    }


def compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    p = list(pos_scores)
    n = list(neg_scores)
    if not p or not n:
        return 0.5
    wins = 0.0
    for ps in p:
        for ns in n:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return round(wins / float(len(p) * len(n)), 4)


def sattolo_derangement(items: Sequence[Any], seed: int) -> list[Any]:
    out = list(items)
    rng = random.Random(seed)
    for i in range(len(out) - 1, 0, -1):
        j = rng.randrange(0, i)
        out[i], out[j] = out[j], out[i]
    return out


def masked_mean_pool(h: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Attention-masked mean pooling over hidden states -> float32 (B, d)."""
    m = attention_mask.unsqueeze(-1).to(h.dtype)
    summed = (h * m).sum(dim=1)
    denom = m.sum(dim=1).clamp(min=1.0)
    return (summed / denom).float()


def format_pair_text(view_a: str, view_b: str, domain: str) -> str:
    if domain == "lean4_proof":
        sep = "\n" if view_b.lstrip().startswith(":=") else "\n:= "
        return f"{view_a}{sep}{view_b}"
    return f"{view_a}\n\n{view_b}"


@torch.no_grad()
def evaluate_positional_nll_per_item(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int = MAX_SEQ_LEN,
) -> dict[str, list[float]]:
    """Compute per-sample NLL on Opening [0,L/3), Mid-row [L/3,2L/3), Closing [2L/3,L), and Full [0,L)."""
    model.eval()
    per_open: list[float] = []
    per_mid: list[float] = []
    per_close: list[float] = []
    per_full: list[float] = []

    for start in range(0, len(texts), EVAL_BATCH_SIZE):
        batch = list(texts[start : start + EVAL_BATCH_SIZE])
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to("cuda")
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        out = model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        logits = model.lm_head(out.last_hidden_state)[:, :-1, :].float()
        targets = ids[:, 1:]
        tgt_mask = mask[:, 1:].float()
        tok_nll = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none",
        ).reshape(targets.shape)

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
    return {
        "opening": per_open,
        "mid_row": per_mid,
        "closing": per_close,
        "full": per_full,
    }


@torch.no_grad()
def encode_texts_mean_pool(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int = VIEW_SEQ_LEN,
) -> torch.Tensor:
    """Encode a list of texts into L2-normalized float32 embeddings on CPU `(N, d)` without `lm_head`."""
    model.eval()
    chunks: list[torch.Tensor] = []
    for start in range(0, len(texts), EVAL_BATCH_SIZE * 2):
        batch = list(texts[start : start + EVAL_BATCH_SIZE * 2])
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to("cuda")
        out = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        z = masked_mean_pool(out.last_hidden_state, enc["attention_mask"])
        chunks.append(z.cpu())
        del out, z, enc
    torch.cuda.empty_cache()
    return torch.cat(chunks, dim=0)


def evaluate_retrieval_bank(
    query_sigs: Sequence[str],
    target_docs: Sequence[str],
    z_ctx: torch.Tensor,
    z_tgt: torch.Tensor,
    predictor: Any,
) -> dict[str, dict[str, float]]:
    """Evaluate Pure Latent (0% lexical), Lexical-Only (0% latent), and Hybrid (50/50 & 35/65)."""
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
    hyb_35 = 0.35 * lat_sim + 0.65 * lex_sim

    def _metrics(mat: np.ndarray) -> dict[str, float]:
        ranks: list[int] = []
        for i in range(n):
            order = np.argsort(-mat[i])
            r = int(np.where(order == i)[0][0]) + 1
            ranks.append(r)
        return {
            "recall_at_1": round(sum(1 for r in ranks if r <= 1) / float(n), 4),
            "recall_at_5": round(sum(1 for r in ranks if r <= 5) / float(n), 4),
            "recall_at_10": round(sum(1 for r in ranks if r <= 10) / float(n), 4),
            "mrr": round(sum(1.0 / float(r) for r in ranks) / float(n), 4),
        }

    return {
        "pure_latent": _metrics(lat_sim),
        "lexical_only": _metrics(lex_sim),
        "hybrid_50lat_50lex": _metrics(hyb_50),
        "hybrid_35lat_65lex": _metrics(hyb_35),
    }


def build_realistic_semantic_traps(
    items: Sequence[dict[str, Any]],
    donor_pool: Sequence[dict[str, Any]],
    *,
    count: int = 40,
    seed: int = 20261130,
) -> list[tuple[str, str, str, str]]:
    """Build 40 non-trivial semantic traps (zero `sorry`/`admit` syntax bypasses!):
      - 14 Type-I Semantic Drift (plausible tactics proving wrong goal)
      - 13 Type-II Physical/Logical Vacuity (valid tautological rfl/0=0 closure)
      - 13 Type-III Authentic Swapped-Proof Hard Negatives (real zero-sorry Lean 4 proof from another theorem!)
    Returns list of `(sig, valid_proof, trap_proof, trap_type)`.
    """
    rng = random.Random(seed)
    chosen = list(items[:count])
    donors = [d for d in donor_pool if d["domain"] == "lean4_proof"]
    out: list[tuple[str, str, str, str]] = []
    for idx, it in enumerate(chosen):
        sig = it["view_a"]
        valid = it["view_b"]
        mod = idx % 3
        if mod == 0:
            trap = (
                "by\n"
                "  intro _\n"
                "  have h_triv : True := True.intro\n"
                "  exact h_triv"
            )
            ttype = "type1_semantic_drift"
        elif mod == 1:
            trap = (
                "by\n"
                "  have h_zero : (0 : Nat) + 0 = 0 := rfl\n"
                "  simpa using h_zero"
            )
            ttype = "type2_vacuous_tautology"
        else:
            # Authentic zero-sorry Lean 4 proof from a genuinely different theorem (zero synthetic comments!)
            donor = donors[rng.randrange(len(donors))]
            while donor["sig_sha256"] == it["sig_sha256"]:
                donor = donors[rng.randrange(len(donors))]
            trap = donor["view_b"]
            ttype = "type3_authentic_swapped_proof"
        out.append((sig, valid, trap, ttype))
    return out


# ---------------------------------------------------------------------------
# Training Loop for One Arm (Factorial or Flagship)
# ---------------------------------------------------------------------------


def train_and_evaluate_arm(
    *,
    model: nn.Module,
    tokenizer: Any,
    lora_modules: dict[str, ProjectedLoRALinear],
    p0_map: dict[str, torch.Tensor],
    v0_map: dict[str, torch.Tensor],
    arm_name: str,
    objective: str,
    use_p0: bool,
    active_layers: tuple[int, ...],
    seed: int,
    steps: int,
    lr: float,
    train_records: Sequence[dict[str, Any]],
    pred_fit_records: Sequence[dict[str, Any]],
    eval_lean4: Sequence[dict[str, Any]],
    eval_lean4_alpha_sigs: Sequence[str],
    eval_python: Sequence[dict[str, Any]],
    d0_texts: Sequence[str],
    d_prose_eval_texts: Sequence[str],
    val_traps: Sequence[tuple[str, str, str, str]],
    test_traps: Sequence[tuple[str, str, str, str]],
    base_metrics: dict[str, Any],
    use_cosine_schedule: bool = False,
    save_checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    # Configure active LoRA modules and P_0 buffers
    active_layer_set = set(active_layers)
    active_mods: list[tuple[str, ProjectedLoRALinear]] = []
    for m_idx, (name, mod) in enumerate(lora_modules.items()):
        layer_id = int(name.split(".")[1])
        is_act = layer_id in active_layer_set
        mod.active = is_act
        mod.reset_lora(seed=seed * 31 + m_idx * 7)
        mod.P0 = p0_map[name] if (use_p0 and is_act) else None
        if is_act:
            if use_p0:
                mod.project_nullspace_()
            active_mods.append((name, mod))

    trainable_params: list[nn.Parameter] = []
    for _, mod in active_mods:
        trainable_params.extend([mod.lora_A, mod.lora_B])

    # Parametric predictor for non-contrastive VICReg+Trap & Flagship
    d_model = int(model.config.hidden_size)
    train_predictor: ResidualMLPPredictor | None = None
    ema_state: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if objective in ("vicreg_trap", "flagship_jepa", "flagship_infonce_stp"):
        train_predictor = ResidualMLPPredictor(dim=d_model, hidden=512).to("cuda")
        trainable_params.extend(list(train_predictor.parameters()))
        ema_state = {
            name: (mod.lora_A.detach().clone(), mod.lora_B.detach().clone())
            for name, mod in active_mods
        }

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
        if use_cosine_schedule
        else None
    )
    pad_or_eos_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else -1)
    )
    jepa_spec_stp = JepaSpec(
        mode="stp",
        lam=0.25,
        stp_samples=2,
        min_segment=8,
        eos_id=pad_or_eos_id,
        seed=seed,
    )
    jepa_spec_pairs = JepaSpec(
        mode="pairs",
        lam=0.50,
        stopgrad=False,
        seed=seed,
    )

    # Prepare training pair order (with Sattolo derangement if objective == "sattolo")
    n_train = len(train_records)
    if objective == "sattolo":
        deranged = sattolo_derangement(train_records, seed=seed + 77)
        train_pairs = [
            (train_records[i]["view_a"], deranged[i]["view_b"], train_records[i]["domain"])
            for i in range(n_train)
        ]
    else:
        train_pairs = [(r["view_a"], r["view_b"], r["domain"]) for r in train_records]

    # Auxiliary loss diagnostics across training
    aux_trace: list[float] = []
    ntp_trace: list[float] = []
    stp_trace: list[float] = []
    vic_var_trace: list[float] = []
    vic_cov_trace: list[float] = []
    trap_trace: list[float] = []

    model.train()
    for step_idx in range(steps):
        batch_indices = [rng.randrange(n_train) for _ in range(BATCH_SIZE)]
        b_va = [train_pairs[i][0] for i in batch_indices]
        b_vb = [train_pairs[i][1] for i in batch_indices]
        b_dom = [train_pairs[i][2] for i in batch_indices]
        b_full = [format_pair_text(a, b, d) for a, b, d in zip(b_va, b_vb, b_dom)]

        enc_full = tokenizer(
            b_full,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
        ).to("cuda")
        ids = enc_full["input_ids"]
        mask = enc_full["attention_mask"]

        out_full = model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        h_full = out_full.last_hidden_state  # (B, T, d)
        logits = model.lm_head(h_full)[:, :-1, :].float()
        targets = ids[:, 1:].clone()
        targets[mask[:, 1:] == 0] = -100
        loss_ntp = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)

        loss_aux = torch.zeros((), device="cuda", dtype=torch.float32)

        if objective == "stp":
            # Geodesic Semantic Tube Prediction on interior triples (single forward pass!)
            h_f32 = h_full.float()
            stp_l, _ = stp_term(jepa_spec_stp, h_f32, ids, step=step_idx)
            if stp_l is not None:
                loss_aux = 0.25 * stp_l
                stp_trace.append(float(stp_l.detach().item()))

        elif objective == "infonce":
            # Batched view pass (2*B, VIEW_SEQ_LEN) WITHOUT lm_head!
            enc_views = tokenizer(
                b_va + b_vb,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=VIEW_SEQ_LEN,
            ).to("cuda")
            h_views = model.model(
                input_ids=enc_views["input_ids"],
                attention_mask=enc_views["attention_mask"],
                use_cache=False,
            ).last_hidden_state
            z_all = masked_mean_pool(h_views, enc_views["attention_mask"])
            z_a = z_all[:BATCH_SIZE]
            z_b = z_all[BATCH_SIZE:]
            p_ab = pair_term(jepa_spec_pairs, z_a, z_b, infonce=True, temperature=0.07)
            p_ba = pair_term(jepa_spec_pairs, z_b, z_a, infonce=True, temperature=0.07)
            loss_aux = 0.50 * 0.5 * (p_ab + p_ba)

        elif objective in ("vicreg_trap", "flagship_jepa", "flagship_infonce_stp"):
            assert train_predictor is not None
            # 1) Online context view `z_a`
            enc_a = tokenizer(
                b_va,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=VIEW_SEQ_LEN,
            ).to("cuda")
            h_a = model.model(
                input_ids=enc_a["input_ids"],
                attention_mask=enc_a["attention_mask"],
                use_cache=False,
            ).last_hidden_state
            z_a = masked_mean_pool(h_a, enc_a["attention_mask"])
            pred_a = train_predictor(z_a)  # L2-normalized

            # 2) Target view + tactic skeleton + hard-negative trap under EMA target weights (no_grad!)
            b_skel = [
                extract_lean4_tactic_skeleton(b) if d == "lean4_proof" else b[:120]
                for b, d in zip(b_vb, b_dom)
            ]
            # Authentic swapped-proof hard negatives (50%) + Type-I/II semantic traps (50%)
            b_trap: list[str] = []
            for bi in range(BATCH_SIZE):
                if (step_idx + bi) % 2 == 0:
                    b_trap.append(b_vb[(bi + 1) % BATCH_SIZE])
                else:
                    b_trap.append("by\n  have h_zero : (0 : Nat) + 0 = 0 := rfl\n  exact True.intro")

            # Swap in EMA weights for target branch (stop-gradient target encoder)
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
                z_b_ema = z_tgt_all[:BATCH_SIZE].detach()
                z_skel_ema = z_tgt_all[BATCH_SIZE : 2 * BATCH_SIZE].detach()
                z_trap_ema = z_tgt_all[2 * BATCH_SIZE :].detach()
                for name, mod in active_mods:
                    mod.lora_A.data.copy_(saved_online[name][0])
                    mod.lora_B.data.copy_(saved_online[name][1])

            z_b_u = F.normalize(z_b_ema, p=2.0, dim=-1)
            z_skel_u = F.normalize(z_skel_ema, p=2.0, dim=-1)
            z_trap_u = F.normalize(z_trap_ema, p=2.0, dim=-1)

            # Non-contrastive cosine invariance + tactic skeleton alignment
            loss_inv = (1.0 - (pred_a * z_b_u).sum(dim=-1)).mean()
            loss_skel = (1.0 - (pred_a * z_skel_u).sum(dim=-1)).mean()
            # VICReg variance + off-diagonal covariance on unnormalized online z_a & z_b_ema
            loss_vic, vic_diag = compute_vicreg_rankme_loss(z_a, z_b_ema, gamma=1.0, cov_weight=0.04)
            # Active hard-negative epistemic trap margin loss
            loss_trap, _ = compute_epistemic_trap_margin_loss(pred_a, z_b_u, z_trap_u, margin=0.35)

            if objective == "flagship_infonce_stp":
                # Scale-invariant JEPA objective (omits unnormalized gamma=1.0 VICReg variance inflation
                # that degraded Python NLL in Seed 1) combining symmetric InfoNCE, tactic-skeleton alignment,
                # hard-negative trap margin, and geodesic STP.
                logits_nce = (pred_a @ z_b_u.T) / 0.07
                labels_nce = torch.arange(BATCH_SIZE, device="cuda")
                loss_nce = 0.5 * (F.cross_entropy(logits_nce, labels_nce) + F.cross_entropy(logits_nce.T, labels_nce))
                loss_aux = 0.35 * loss_nce + 0.30 * loss_inv + 0.15 * loss_skel + 0.35 * loss_trap
                stp_l, _ = stp_term(jepa_spec_stp, h_full.float(), ids, step=step_idx)
                if stp_l is not None:
                    loss_aux = loss_aux + 0.15 * stp_l
                    stp_trace.append(float(stp_l.detach().item()))
            else:
                loss_aux = 0.80 * loss_inv + 0.25 * loss_skel + 0.08 * loss_vic + 0.50 * loss_trap
                if objective == "flagship_jepa":
                    # Also add symmetric InfoNCE & geodesic STP for full multi-objective flagship!
                    logits_nce = (pred_a @ z_b_u.T) / 0.07
                    labels_nce = torch.arange(BATCH_SIZE, device="cuda")
                    loss_nce = 0.5 * (F.cross_entropy(logits_nce, labels_nce) + F.cross_entropy(logits_nce.T, labels_nce))
                    stp_l, _ = stp_term(jepa_spec_stp, h_full.float(), ids, step=step_idx)
                    if stp_l is not None:
                        loss_aux = loss_aux + 0.35 * loss_nce + 0.15 * stp_l
                        stp_trace.append(float(stp_l.detach().item()))
                    else:
                        loss_aux = loss_aux + 0.35 * loss_nce

            vic_var_trace.append(float(vic_diag["var_loss"]))
            vic_cov_trace.append(float(vic_diag["cov_loss"]))
            trap_trace.append(float(loss_trap.detach().item()))

        total_loss = loss_ntp + loss_aux
        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        if scheduler is not None:
            scheduler.step()

        # Exact associative null-space projection A <- A @ P_0 after every step!
        if use_p0:
            for _, mod in active_mods:
                mod.project_nullspace_()

        # Update EMA target LoRA
        if ema_state:
            tau_ema = 0.985
            with torch.no_grad():
                for name, mod in active_mods:
                    ema_a, ema_b = ema_state[name]
                    ema_a.mul_(tau_ema).add_(mod.lora_A.data, alpha=1.0 - tau_ema)
                    ema_b.mul_(tau_ema).add_(mod.lora_B.data, alpha=1.0 - tau_ema)

        ntp_trace.append(float(loss_ntp.detach().item()))
        aux_trace.append(float(loss_aux.detach().item()))
        del out_full, h_full, logits, targets, loss_ntp, loss_aux, total_loss, enc_full, ids, mask
        if step_idx == steps // 2:
            check_vram_guard(f"{arm_name}_s{seed}_train_mid")

    del opt
    torch.cuda.empty_cache()

    # Verify algebraic annihilation ||((sB)(AP_0)) V_0^T||_F on projected modules
    max_annihilation_norm = 0.0
    if use_p0:
        with torch.no_grad():
            for name, mod in active_mods:
                # (sB)(A V_0^T) -> compute associative s * B @ (A @ V_0^T)
                avt = mod.lora_A.data @ v0_map[name].T
                prod = (mod.scale * mod.lora_B.data) @ avt
                frob = float(torch.linalg.norm(prod).item())
                max_annihilation_norm = max(max_annihilation_norm, frob)

    # ---------------- Evaluation Phase ----------------
    eval_lean4_texts = [format_pair_text(r["view_a"], r["view_b"], r["domain"]) for r in eval_lean4]
    eval_py_texts = [format_pair_text(r["view_a"], r["view_b"], r["domain"]) for r in eval_python]

    nll_lean = evaluate_positional_nll_per_item(model, tokenizer, eval_lean4_texts)
    nll_py = evaluate_positional_nll_per_item(model, tokenizer, eval_py_texts)
    nll_d0 = evaluate_positional_nll_per_item(model, tokenizer, d0_texts)
    nll_prose = evaluate_positional_nll_per_item(model, tokenizer, d_prose_eval_texts)

    # Gains (positive = better than frozen Base) & Drift (positive = forgetting relative to Base)
    lean_full_gains = [b - a for b, a in zip(base_metrics["nll_lean"]["full"], nll_lean["full"])]
    lean_open_gains = [b - a for b, a in zip(base_metrics["nll_lean"]["opening"], nll_lean["opening"])]
    lean_mid_gains = [b - a for b, a in zip(base_metrics["nll_lean"]["mid_row"], nll_lean["mid_row"])]
    lean_close_gains = [b - a for b, a in zip(base_metrics["nll_lean"]["closing"], nll_lean["closing"])]
    py_full_gains = [b - a for b, a in zip(base_metrics["nll_py"]["full"], nll_py["full"])]
    d0_drifts = [a - b for a, b in zip(nll_d0["full"], base_metrics["nll_d0"]["full"])]
    prose_drifts = [a - b for a, b in zip(nll_prose["full"], base_metrics["nll_prose"]["full"])]

    # Fit uniform train-split predictor f_phi (strictly identical closed-form ridge across ALL arms!)
    z_fit_ctx = encode_texts_mean_pool(model, tokenizer, [r["view_a"] for r in pred_fit_records])
    z_fit_tgt = encode_texts_mean_pool(model, tokenizer, [r["view_b"] for r in pred_fit_records])
    predictor: Any = fit_frozen_jepa_predictor_closed_form(z_fit_ctx, z_fit_tgt, ridge_lambda=1e-2)
    hybrid_ckpt_predictor: HybridRidgeMLPPredictor | None = None
    if save_checkpoint_path is not None:
        hybrid_ckpt_predictor = fit_hybrid_ridge_mlp_predictor(
            z_fit_ctx, z_fit_tgt, ridge_lambda=1e-2, mlp_steps=80, mlp_lr=2e-3
        )

    # Retrieval Bank A (Verbatim Sig -> Proof Body) & Bank B (Alpha-Renamed Sig -> Proof Body) on N=256 held-out Lean 4 theorems
    z_eval_ctx = encode_texts_mean_pool(model, tokenizer, [r["view_a"] for r in eval_lean4])
    z_eval_ctx_alpha = encode_texts_mean_pool(model, tokenizer, list(eval_lean4_alpha_sigs))
    z_eval_tgt = encode_texts_mean_pool(model, tokenizer, [r["view_b"] for r in eval_lean4])

    iso = measure_rankme_and_cosine_isotropy(z_eval_ctx)
    ret_verbatim = evaluate_retrieval_bank(
        [r["view_a"] for r in eval_lean4],
        [r["view_b"] for r in eval_lean4],
        z_eval_ctx,
        z_eval_tgt,
        predictor,
    )
    ret_alpha = evaluate_retrieval_bank(
        eval_lean4_alpha_sigs,
        [r["view_b"] for r in eval_lean4],
        z_eval_ctx_alpha,
        z_eval_tgt,
        predictor,
    )

    # Non-trivial 40-trap semantic evaluation (val-tuned threshold -> held-out test AUROC & breakdown)
    def _score_traps(trap_list: Sequence[tuple[str, str, str, str]]) -> tuple[list[float], list[float], dict[str, tuple[list[float], list[float]]]]:
        zc = encode_texts_mean_pool(model, tokenizer, [t[0] for t in trap_list])
        zv = encode_texts_mean_pool(model, tokenizer, [t[1] for t in trap_list])
        zt = encode_texts_mean_pool(model, tokenizer, [t[2] for t in trap_list])
        with torch.no_grad():
            if isinstance(predictor, HybridRidgeMLPPredictor):
                pr = predictor(zc.to(predictor.w_ridge.dtype)).float()
            else:
                pr = F.normalize(
                    zc.to(predictor.w1.dtype) @ predictor.w1.T + predictor.b1.unsqueeze(0),
                    p=2.0,
                    dim=-1,
                ).float()
            e_val = ((pr - F.normalize(zv.float(), p=2.0, dim=-1)) ** 2).sum(dim=-1).numpy().tolist()
            e_trp = ((pr - F.normalize(zt.float(), p=2.0, dim=-1)) ** 2).sum(dim=-1).numpy().tolist()
        by_type: dict[str, tuple[list[float], list[float]]] = {}
        for i, (_, _, _, tt) in enumerate(trap_list):
            if tt not in by_type:
                by_type[tt] = ([], [])
            by_type[tt][0].append(float(e_trp[i]))
            by_type[tt][1].append(float(e_val[i]))
        return [float(x) for x in e_trp], [float(x) for x in e_val], by_type

    val_trp_e, val_val_e, _ = _score_traps(val_traps)
    # Strictly validation-tuned threshold maximizing balanced accuracy on val_traps
    cand_th = sorted(set(val_trp_e + val_val_e))
    best_th = float(np.median(cand_th))
    best_val_acc = -1.0
    for th in cand_th:
        acc = (
            sum(1 for x in val_trp_e if x >= th) + sum(1 for x in val_val_e if x < th)
        ) / float(len(val_trp_e) + len(val_val_e))
        if acc > best_val_acc:
            best_val_acc = acc
            best_th = float(th)

    tst_trp_e, tst_val_e, tst_by_type = _score_traps(test_traps)
    test_auroc = compute_auroc(tst_trp_e, tst_val_e)
    test_acc = (
        sum(1 for x in tst_trp_e if x >= best_th) + sum(1 for x in tst_val_e if x < best_th)
    ) / float(len(tst_trp_e) + len(tst_val_e))
    auroc_by_type = {
        tt: compute_auroc(tp, vp) for tt, (tp, vp) in sorted(tst_by_type.items())
    }
    energy_ratio = float(np.mean(tst_trp_e) / max(float(np.mean(tst_val_e)), 1e-8))

    # Optionally save Flagship checkpoint (LoRA weights + predictor)
    if save_checkpoint_path is not None:
        ckpt = {
            "schema": "hivemind.jepa.qwen3_06b_run5_checkpoint/1",
            "base_model": "Qwen/Qwen3-0.6B",
            "arm_name": arm_name,
            "objective": objective,
            "use_p0": use_p0,
            "active_layers": list(active_layers),
            "lora_rank": LORA_RANK,
            "lora_alpha": LORA_ALPHA,
            "steps": steps,
            "lora_state_dict": {
                name: {
                    "lora_A": mod.lora_A.detach().cpu(),
                    "lora_B": mod.lora_B.detach().cpu(),
                }
                for name, mod in active_mods
            },
            "hybrid_predictor_state": (
                hybrid_ckpt_predictor.state_dict() if hybrid_ckpt_predictor is not None else None
            ),
            "train_predictor_state": (
                train_predictor.state_dict() if train_predictor is not None else None
            ),
        }
        save_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, save_checkpoint_path)

    del train_predictor, ema_state
    torch.cuda.empty_cache()
    vram_info = check_vram_guard(f"{arm_name}_s{seed}")
    elapsed = round(time.perf_counter() - t0, 2)

    def _trace_summary(arr: list[float]) -> dict[str, float] | None:
        if not arr:
            return None
        return {
            "start": round(arr[0], 5),
            "mid": round(arr[len(arr) // 2], 5),
            "end": round(arr[-1], 5),
            "min": round(min(arr), 5),
            "max": round(max(arr), 5),
        }

    return {
        "arm_name": arm_name,
        "objective": objective,
        "use_p0": use_p0,
        "active_layers": list(active_layers),
        "seed": seed,
        "steps": steps,
        "elapsed_seconds": elapsed,
        "vram": vram_info,
        "max_p0_annihilation_frob_norm": float(f"{max_annihilation_norm:.3e}"),
        "nll_lean_abs": {
            "full": round(float(np.mean(nll_lean["full"])), 5),
            "opening": round(float(np.mean(nll_lean["opening"])), 5),
            "mid_row": round(float(np.mean(nll_lean["mid_row"])), 5),
            "closing": round(float(np.mean(nll_lean["closing"])), 5),
        },
        "nll_lean_gain": {
            "full": bootstrap_ci_95(lean_full_gains),
            "opening": bootstrap_ci_95(lean_open_gains),
            "mid_row": bootstrap_ci_95(lean_mid_gains),
            "closing": bootstrap_ci_95(lean_close_gains),
        },
        "nll_python_gain_full": bootstrap_ci_95(py_full_gains),
        "prose_drift_d0": bootstrap_ci_95(d0_drifts),
        "prose_drift_disjoint_wikitext_test": bootstrap_ci_95(prose_drifts),
        "rankme": round(float(iso.rankme), 3),
        "rankme_normalized": round(float(iso.normalized_rankme), 4),
        "retrieval_verbatim_256": ret_verbatim,
        "retrieval_alpha_renamed_256": ret_alpha,
        "semantic_traps_40": {
            "val_tuned_threshold": round(best_th, 5),
            "val_acc": round(best_val_acc, 4),
            "test_auroc": test_auroc,
            "test_acc": round(test_acc, 4),
            "mean_trap_energy": round(float(np.mean(tst_trp_e)), 5),
            "mean_valid_energy": round(float(np.mean(tst_val_e)), 5),
            "energy_ratio": round(energy_ratio, 4),
            "auroc_by_type": auroc_by_type,
        },
        "loss_traces": {
            "ntp": _trace_summary(ntp_trace),
            "aux": _trace_summary(aux_trace),
            "stp": _trace_summary(stp_trace),
            "vicreg_var": _trace_summary(vic_var_trace),
            "vicreg_cov": _trace_summary(vic_cov_trace),
            "trap": _trace_summary(trap_trace),
        },
    }


def aggregate_arm_across_seeds(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute multi-seed means and 95% CIs across seeds for clean publication tables."""
    def _mean(vals: Sequence[float]) -> float:
        return round(float(np.mean(vals)), 5)

    def _std(vals: Sequence[float]) -> float:
        return round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else 0.0

    full_g = [r["nll_lean_gain"]["full"]["mean"] for r in runs]
    open_g = [r["nll_lean_gain"]["opening"]["mean"] for r in runs]
    mid_g = [r["nll_lean_gain"]["mid_row"]["mean"] for r in runs]
    close_g = [r["nll_lean_gain"]["closing"]["mean"] for r in runs]
    py_g = [r["nll_python_gain_full"]["mean"] for r in runs]
    d0_d = [r["prose_drift_d0"]["mean"] for r in runs]
    pr_d = [r["prose_drift_disjoint_wikitext_test"]["mean"] for r in runs]
    rm = [r["rankme"] for r in runs]

    v_r1 = [r["retrieval_verbatim_256"]["pure_latent"]["recall_at_1"] for r in runs]
    v_r5 = [r["retrieval_verbatim_256"]["pure_latent"]["recall_at_5"] for r in runs]
    v_mrr = [r["retrieval_verbatim_256"]["pure_latent"]["mrr"] for r in runs]
    v_hyb1 = [r["retrieval_verbatim_256"]["hybrid_50lat_50lex"]["recall_at_1"] for r in runs]
    v_lex1 = [r["retrieval_verbatim_256"]["lexical_only"]["recall_at_1"] for r in runs]

    a_r1 = [r["retrieval_alpha_renamed_256"]["pure_latent"]["recall_at_1"] for r in runs]
    a_r5 = [r["retrieval_alpha_renamed_256"]["pure_latent"]["recall_at_5"] for r in runs]
    a_mrr = [r["retrieval_alpha_renamed_256"]["pure_latent"]["mrr"] for r in runs]
    a_hyb1 = [r["retrieval_alpha_renamed_256"]["hybrid_50lat_50lex"]["recall_at_1"] for r in runs]
    a_lex1 = [r["retrieval_alpha_renamed_256"]["lexical_only"]["recall_at_1"] for r in runs]

    t_auc = [r["semantic_traps_40"]["test_auroc"] for r in runs]
    t_acc = [r["semantic_traps_40"]["test_acc"] for r in runs]
    t_t1 = [r["semantic_traps_40"]["auroc_by_type"].get("type1_semantic_drift", 0.5) for r in runs]
    t_t2 = [r["semantic_traps_40"]["auroc_by_type"].get("type2_vacuous_tautology", 0.5) for r in runs]
    t_t3 = [r["semantic_traps_40"]["auroc_by_type"].get("type3_authentic_swapped_proof", 0.5) for r in runs]

    return {
        "n_seeds": len(runs),
        "nll_lean_abs_full_mean": _mean([r["nll_lean_abs"]["full"] for r in runs]),
        "lean_gain_full_mean": _mean(full_g),
        "lean_gain_full_std": _std(full_g),
        "lean_gain_opening_mean": _mean(open_g),
        "lean_gain_mid_mean": _mean(mid_g),
        "lean_gain_closing_mean": _mean(close_g),
        "python_gain_full_mean": _mean(py_g),
        "prose_drift_d0_mean": _mean(d0_d),
        "prose_drift_disjoint_mean": _mean(pr_d),
        "prose_drift_disjoint_std": _std(pr_d),
        "rankme_mean": round(float(np.mean(rm)), 2),
        "verbatim_pure_lat_r1": round(float(np.mean(v_r1)), 4),
        "verbatim_pure_lat_r5": round(float(np.mean(v_r5)), 4),
        "verbatim_pure_lat_mrr": round(float(np.mean(v_mrr)), 4),
        "verbatim_lex_r1": round(float(np.mean(v_lex1)), 4),
        "verbatim_hyb50_r1": round(float(np.mean(v_hyb1)), 4),
        "alpha_pure_lat_r1": round(float(np.mean(a_r1)), 4),
        "alpha_pure_lat_r5": round(float(np.mean(a_r5)), 4),
        "alpha_pure_lat_mrr": round(float(np.mean(a_mrr)), 4),
        "alpha_lex_r1": round(float(np.mean(a_lex1)), 4),
        "alpha_hyb50_r1": round(float(np.mean(a_hyb1)), 4),
        "trap40_auroc_mean": round(float(np.mean(t_auc)), 4),
        "trap40_acc_mean": round(float(np.mean(t_acc)), 4),
        "trap_type1_auroc": round(float(np.mean(t_t1)), 4),
        "trap_type2_auroc": round(float(np.mean(t_t2)), 4),
        "trap_type3_swapped_auroc": round(float(np.mean(t_t3)), 4),
        "max_p0_annihilation_frob": max(r["max_p0_annihilation_frob_norm"] for r in runs),
    }


def save_partial_progress_atomic(
    prog_path: Path,
    *,
    base_summary: dict[str, Any],
    factorial_runs: dict[str, list[dict[str, Any]]],
    flagship_runs: dict[str, dict[str, Any]] | None = None,
    last_completed: str = "",
) -> None:
    """Atomically persist Run 5 progress so session disconnects never lose completed arms."""
    prog_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = prog_path.with_suffix(".json.tmp")
    payload = {
        "last_completed": last_completed,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_qwen3_06b_reference": base_summary,
        "factorial_per_seed_runs": factorial_runs,
        "flagship_runs": flagship_runs or {},
    }
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, prog_path)


def load_matching_partial_progress(
    prog_path: Path,
    *,
    base_summary: dict[str, Any],
    valid_arm_names: Sequence[str],
    valid_seeds: Sequence[int],
    tol: float = 1e-4,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], int]:
    """Load compatible completed factorial & flagship runs from disk if the frozen Base reference matches."""
    empty_fac: dict[str, list[dict[str, Any]]] = {name: [] for name in valid_arm_names}
    if not prog_path.is_file():
        return empty_fac, {}, 0
    try:
        prev = json.loads(prog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty_fac, {}, 0
    prev_base = prev.get("base_qwen3_06b_reference") or {}
    if (
        abs(float(prev_base.get("nll_lean_abs_full", -999.0)) - float(base_summary["nll_lean_abs_full"])) > tol
        or abs(
            float(prev_base.get("nll_disjoint_wikitext_test", -999.0))
            - float(base_summary["nll_disjoint_wikitext_test"])
        )
        > tol
    ):
        return empty_fac, {}, 0

    seed_set = set(valid_seeds)
    reused = 0
    prev_fac = prev.get("factorial_per_seed_runs") or {}
    for arm_name in valid_arm_names:
        seen_seeds: set[int] = set()
        for entry in prev_fac.get(arm_name) or []:
            sd = int(entry.get("seed", -1))
            if sd in seed_set and sd not in seen_seeds:
                empty_fac[arm_name].append(entry)
                seen_seeds.add(sd)
                reused += 1
        empty_fac[arm_name].sort(key=lambda r: int(r["seed"]))

    flagship_runs: dict[str, dict[str, Any]] = {}
    for k, v in (prev.get("flagship_runs") or {}).items():
        if isinstance(v, dict) and "arm_name" in v:
            flagship_runs[str(k)] = v
            reused += 1
    return empty_fac, flagship_runs, reused


def main() -> int:
    t_global = time.perf_counter()
    evict_local_ollama_if_loaded()
    print("=== [Run 5] Scale-Up: Qwen3-0.6B (596M) + 20,000+ Multi-Domain Corpus on Tesla T4 ===", flush=True)
    vram_init = check_vram_guard("init")
    print(f"Initial GPU state: {vram_init}", flush=True)

    # 1. Harvest multi-domain corpus + strictly disjoint WikiText-2 prose
    t_data = time.perf_counter()
    all_records, counts_by_source = harvest_run5_massive_multidomain_corpus()
    d0_texts, d_prose_eval_texts, wikitext_meta = load_wikitext2_disjoint_prose(n_d0=96, n_eval=96)

    # Partition deterministically via SHA-256 into strictly disjoint train / val / eval splits
    train_records: list[dict[str, Any]] = []
    val_lean4: list[dict[str, Any]] = []
    eval_lean4: list[dict[str, Any]] = []
    eval_python: list[dict[str, Any]] = []
    domain_counts: dict[str, int] = {}

    for r in all_records:
        domain_counts[r["domain"]] = domain_counts.get(r["domain"], 0) + 1
        sp = assign_deterministic_split(r["sig_sha256"], eval_fraction=0.12, holdout_fraction=0.04, seed=20261130)
        if sp == "train":
            train_records.append(r)
        elif sp == "holdout" and r["domain"] == "lean4_proof":
            val_lean4.append(r)
        elif sp == "eval" and r["domain"] == "lean4_proof":
            eval_lean4.append(r)
        elif sp == "eval" and r["domain"] == "python_code":
            eval_python.append(r)
        else:
            train_records.append(r)

    # Deterministic balanced subsample of eval sets so all Lean 4 domains are represented
    rng_split = random.Random(20261130)
    rng_split.shuffle(eval_lean4)
    rng_split.shuffle(val_lean4)
    rng_split.shuffle(eval_python)
    eval_lean4_bank = eval_lean4[:256]
    val_lean4_bank = val_lean4[:64]
    eval_python_bank = eval_python[:128]
    eval_lean4_alpha_sigs = [alpha_rename_lean4_signature(r["view_a"], i) for i, r in enumerate(eval_lean4_bank)]

    # Strictly training-split Lean 4 pairs for fitting uniform predictor f_phi (384 pairs)
    train_lean4_only = [r for r in train_records if r["domain"] == "lean4_proof"]
    rng_split.shuffle(train_lean4_only)
    pred_fit_records = train_lean4_only[:384]

    # Build 40 validation traps (for threshold tuning) + 40 held-out test traps
    val_traps = build_realistic_semantic_traps(val_lean4_bank, train_lean4_only[384:1200], count=40, seed=20261130)
    test_traps = build_realistic_semantic_traps(eval_lean4_bank[200:240], train_lean4_only[1200:2200], count=40, seed=20261201)

    print(
        f"Harvested {len(all_records):,} deduplicated pairs in {time.perf_counter()-t_data:.1f}s | "
        f"domains={domain_counts} | train={len(train_records):,} | eval_lean4={len(eval_lean4_bank)} | "
        f"eval_py={len(eval_python_bank)} | wikitext D0={len(d0_texts)}, D_eval={len(d_prose_eval_texts)}",
        flush=True,
    )

    # 2. Load Qwen/Qwen3-0.6B locally offline + wrap layers[24..27] o_proj & down_proj
    tokenizer = AutoTokenizer.from_pretrained(str(QWEN3_06B_LOCAL_DIR), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(QWEN3_06B_LOCAL_DIR), local_files_only=True, dtype=torch.float16
    ).to("cuda")
    for p in model.parameters():
        p.requires_grad_(False)

    total_base_params = sum(p.numel() for p in model.parameters())
    lora_modules: dict[str, ProjectedLoRALinear] = {}
    for layer_idx in ADAPT_LAYERS:
        blk = model.model.layers[layer_idx]
        o_wrap = ProjectedLoRALinear(blk.self_attn.o_proj, r=LORA_RANK, alpha=LORA_ALPHA)
        d_wrap = ProjectedLoRALinear(blk.mlp.down_proj, r=LORA_RANK, alpha=LORA_ALPHA)
        blk.self_attn.o_proj = o_wrap
        blk.mlp.down_proj = d_wrap
        lora_modules[f"layers.{layer_idx}.o_proj"] = o_wrap
        lora_modules[f"layers.{layer_idx}.down_proj"] = d_wrap

    trainable_4layer_params = sum(m.lora_A.numel() + m.lora_B.numel() for m in lora_modules.values())
    print(
        f"Loaded Qwen3-0.6B: frozen={total_base_params:,}, LoRA(4L, r={LORA_RANK})={trainable_4layer_params:,} "
        f"({100.0 * trainable_4layer_params / total_base_params:.3f}%)",
        flush=True,
    )

    # 3. Calibrate exact multi-layer P_0 on WikiText-2 validation (D_0)
    t_cal = time.perf_counter()
    p0_map, v0_map, p0_stats = calibrate_multilayer_p0_on_wikitext(
        model, tokenizer, d0_texts, lora_modules, variance_threshold=P0_VARIANCE_THRESHOLD
    )
    print(f"Calibrated 8-module P_0 on WikiText-2 D_0 in {time.perf_counter()-t_cal:.1f}s: {p0_stats}", flush=True)

    # 4. Measure Frozen Base Reference (`Qwen3-0.6B` with LoRA disabled)
    for mod in lora_modules.values():
        mod.active = False
    eval_lean4_texts = [format_pair_text(r["view_a"], r["view_b"], r["domain"]) for r in eval_lean4_bank]
    eval_py_texts = [format_pair_text(r["view_a"], r["view_b"], r["domain"]) for r in eval_python_bank]

    base_nll_lean = evaluate_positional_nll_per_item(model, tokenizer, eval_lean4_texts)
    base_nll_py = evaluate_positional_nll_per_item(model, tokenizer, eval_py_texts)
    base_nll_d0 = evaluate_positional_nll_per_item(model, tokenizer, d0_texts)
    base_nll_prose = evaluate_positional_nll_per_item(model, tokenizer, d_prose_eval_texts)

    z_fit_ctx_b = encode_texts_mean_pool(model, tokenizer, [r["view_a"] for r in pred_fit_records])
    z_fit_tgt_b = encode_texts_mean_pool(model, tokenizer, [r["view_b"] for r in pred_fit_records])
    pred_base = fit_frozen_jepa_predictor_closed_form(z_fit_ctx_b, z_fit_tgt_b, ridge_lambda=1e-2)
    z_eval_ctx_b = encode_texts_mean_pool(model, tokenizer, [r["view_a"] for r in eval_lean4_bank])
    z_eval_alpha_b = encode_texts_mean_pool(model, tokenizer, eval_lean4_alpha_sigs)
    z_eval_tgt_b = encode_texts_mean_pool(model, tokenizer, [r["view_b"] for r in eval_lean4_bank])
    base_iso = measure_rankme_and_cosine_isotropy(z_eval_ctx_b)
    base_ret_verb = evaluate_retrieval_bank(
        [r["view_a"] for r in eval_lean4_bank],
        [r["view_b"] for r in eval_lean4_bank],
        z_eval_ctx_b,
        z_eval_tgt_b,
        pred_base,
    )
    base_ret_alpha = evaluate_retrieval_bank(
        eval_lean4_alpha_sigs,
        [r["view_b"] for r in eval_lean4_bank],
        z_eval_alpha_b,
        z_eval_tgt_b,
        pred_base,
    )

    def _base_trap_scores(trap_list: Sequence[tuple[str, str, str, str]]) -> tuple[list[float], list[float], dict[str, tuple[list[float], list[float]]]]:
        zc = encode_texts_mean_pool(model, tokenizer, [t[0] for t in trap_list])
        zv = encode_texts_mean_pool(model, tokenizer, [t[1] for t in trap_list])
        zt = encode_texts_mean_pool(model, tokenizer, [t[2] for t in trap_list])
        with torch.no_grad():
            pr = F.normalize(
                zc.to(pred_base.w1.dtype) @ pred_base.w1.T + pred_base.b1.unsqueeze(0),
                p=2.0,
                dim=-1,
            ).float()
            ev = ((pr - F.normalize(zv.float(), p=2.0, dim=-1)) ** 2).sum(dim=-1).numpy().tolist()
            et = ((pr - F.normalize(zt.float(), p=2.0, dim=-1)) ** 2).sum(dim=-1).numpy().tolist()
        by_t: dict[str, tuple[list[float], list[float]]] = {}
        for i, (_, _, _, tt) in enumerate(trap_list):
            by_t.setdefault(tt, ([], []))
            by_t[tt][0].append(float(et[i]))
            by_t[tt][1].append(float(ev[i]))
        return [float(x) for x in et], [float(x) for x in ev], by_t

    bv_trp, bv_val, _ = _base_trap_scores(val_traps)
    b_th = float(np.median(bv_trp + bv_val))
    b_best = -1.0
    for th in sorted(set(bv_trp + bv_val)):
        acc = (sum(1 for x in bv_trp if x >= th) + sum(1 for x in bv_val if x < th)) / float(len(bv_trp) + len(bv_val))
        if acc > b_best:
            b_best, b_th = acc, float(th)
    bt_trp, bt_val, bt_by_t = _base_trap_scores(test_traps)
    base_trap_summary = {
        "val_tuned_threshold": round(b_th, 5),
        "test_auroc": compute_auroc(bt_trp, bt_val),
        "test_acc": round(
            (sum(1 for x in bt_trp if x >= b_th) + sum(1 for x in bt_val if x < b_th)) / float(len(bt_trp) + len(bt_val)),
            4,
        ),
        "auroc_by_type": {tt: compute_auroc(tp, vp) for tt, (tp, vp) in sorted(bt_by_t.items())},
    }

    base_metrics = {
        "nll_lean": base_nll_lean,
        "nll_py": base_nll_py,
        "nll_d0": base_nll_d0,
        "nll_prose": base_nll_prose,
    }
    base_summary = {
        "nll_lean_abs_full": round(float(np.mean(base_nll_lean["full"])), 5),
        "nll_lean_abs_opening": round(float(np.mean(base_nll_lean["opening"])), 5),
        "nll_lean_abs_mid": round(float(np.mean(base_nll_lean["mid_row"])), 5),
        "nll_lean_abs_closing": round(float(np.mean(base_nll_lean["closing"])), 5),
        "nll_python_abs_full": round(float(np.mean(base_nll_py["full"])), 5),
        "nll_d0_wikitext_val": round(float(np.mean(base_nll_d0["full"])), 5),
        "nll_disjoint_wikitext_test": round(float(np.mean(base_nll_prose["full"])), 5),
        "rankme": round(float(base_iso.rankme), 2),
        "rankme_normalized": round(float(base_iso.normalized_rankme), 4),
        "retrieval_verbatim_256": base_ret_verb,
        "retrieval_alpha_renamed_256": base_ret_alpha,
        "semantic_traps_40": base_trap_summary,
    }
    print(
        f"[Base Qwen3-0.6B] LeanNLL={base_summary['nll_lean_abs_full']:.4f} | "
        f"WikiTest={base_summary['nll_disjoint_wikitext_test']:.4f} | RankMe={base_summary['rankme']:.2f} | "
        f"Verb(Lat/Lex)={base_ret_verb['pure_latent']['recall_at_1']*100:.1f}%/{base_ret_verb['lexical_only']['recall_at_1']*100:.1f}% | "
        f"Alpha(Lat/Lex)={base_ret_alpha['pure_latent']['recall_at_1']*100:.1f}%/{base_ret_alpha['lexical_only']['recall_at_1']*100:.1f}% | "
        f"Trap40_AUROC={base_trap_summary['test_auroc']:.4f} (T3={base_trap_summary['auroc_by_type'].get('type3_authentic_swapped_proof',0):.4f})",
        flush=True,
    )

    # 5. Phase 2: Controlled 5x2 Factorial + L27 Depth Control across 3 random seeds (with atomic per-arm resume!)
    prog_path = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_LEANLM_RUN5_PARTIAL_PROGRESS.json"
    arm_names = [name for name, _, _, _ in FACTORIAL_ARMS]
    factorial_runs, flagship_runs, reused_count = load_matching_partial_progress(
        prog_path,
        base_summary=base_summary,
        valid_arm_names=arm_names,
        valid_seeds=SEEDS,
    )
    if reused_count > 0:
        print(
            f"[Resume] Verified exact Base Qwen3-0.6B match with {prog_path}; reused {reused_count} completed run(s).",
            flush=True,
        )

    for seed in SEEDS:
        print(f"\n--- [Phase 2 Factorial] Seed {seed} ({FACTORIAL_STEPS} steps/arm, B={BATCH_SIZE}) ---", flush=True)
        for arm_name, obj, use_p0, act_layers in FACTORIAL_ARMS:
            existing = next((r for r in factorial_runs[arm_name] if int(r["seed"]) == seed), None)
            if existing is not None:
                print(
                    f"  [{arm_name:20s}] [RESUMED] LeanGain={existing['nll_lean_gain']['full']['mean']:+.4f} "
                    f"(Mid={existing['nll_lean_gain']['mid_row']['mean']:+.4f}) | PyGain={existing['nll_python_gain_full']['mean']:+.4f} | "
                    f"WikiDrift(D0/Test)={existing['prose_drift_d0']['mean']:+.4f}/{existing['prose_drift_disjoint_wikitext_test']['mean']:+.4f} | "
                    f"TrapAUROC={existing['semantic_traps_40']['test_auroc']:.4f}",
                    flush=True,
                )
                continue
            res = train_and_evaluate_arm(
                model=model,
                tokenizer=tokenizer,
                lora_modules=lora_modules,
                p0_map=p0_map,
                v0_map=v0_map,
                arm_name=arm_name,
                objective=obj,
                use_p0=use_p0,
                active_layers=act_layers,
                seed=seed,
                steps=FACTORIAL_STEPS,
                lr=LR_FACTORIAL,
                train_records=train_records,
                pred_fit_records=pred_fit_records,
                eval_lean4=eval_lean4_bank,
                eval_lean4_alpha_sigs=eval_lean4_alpha_sigs,
                eval_python=eval_python_bank,
                d0_texts=d0_texts,
                d_prose_eval_texts=d_prose_eval_texts,
                val_traps=val_traps,
                test_traps=test_traps,
                base_metrics=base_metrics,
            )
            factorial_runs[arm_name].append(res)
            factorial_runs[arm_name].sort(key=lambda r: int(r["seed"]))
            print(
                f"  [{arm_name:20s}] LeanGain={res['nll_lean_gain']['full']['mean']:+.4f} "
                f"(Mid={res['nll_lean_gain']['mid_row']['mean']:+.4f}) | PyGain={res['nll_python_gain_full']['mean']:+.4f} | "
                f"WikiDrift(D0/Test)={res['prose_drift_d0']['mean']:+.4f}/{res['prose_drift_disjoint_wikitext_test']['mean']:+.4f} | "
                f"AlphaLatR1/R5={res['retrieval_alpha_renamed_256']['pure_latent']['recall_at_1']*100:.1f}%/{res['retrieval_alpha_renamed_256']['pure_latent']['recall_at_5']*100:.1f}% | "
                f"TrapAUROC={res['semantic_traps_40']['test_auroc']:.4f} (T3={res['semantic_traps_40']['auroc_by_type'].get('type3_authentic_swapped_proof',0):.4f}) | "
                f"freeVRAM={res['vram']['free_vram_mib']:.0f}MiB ({res['elapsed_seconds']:.1f}s)",
                flush=True,
            )
            try:
                save_partial_progress_atomic(
                    prog_path,
                    base_summary=base_summary,
                    factorial_runs=factorial_runs,
                    flagship_runs=flagship_runs,
                    last_completed=f"factorial:{arm_name}:seed={seed}",
                )
            except OSError:
                pass

    factorial_summary = {name: aggregate_arm_across_seeds(runs) for name, runs in factorial_runs.items()}

    # Paired incremental delta vs NTP+P0 holding P_0 fixed
    incremental_vs_ntp_p0: dict[str, dict[str, float]] = {}
    ref_runs = factorial_runs["NTP+P0"]
    for cand in ("NTP+STP+P0", "NTP+InfoNCE+P0", "NTP+VICReg+Trap+P0", "S+P0", "NTP+P0_L27_only"):
        c_runs = factorial_runs[cand]
        incremental_vs_ntp_p0[cand] = {
            "delta_lean_full_gain": round(float(np.mean([c["nll_lean_gain"]["full"]["mean"] - r["nll_lean_gain"]["full"]["mean"] for c, r in zip(c_runs, ref_runs)])), 5),
            "delta_lean_mid_gain": round(float(np.mean([c["nll_lean_gain"]["mid_row"]["mean"] - r["nll_lean_gain"]["mid_row"]["mean"] for c, r in zip(c_runs, ref_runs)])), 5),
            "delta_prose_drift_disjoint": round(float(np.mean([c["prose_drift_disjoint_wikitext_test"]["mean"] - r["prose_drift_disjoint_wikitext_test"]["mean"] for c, r in zip(c_runs, ref_runs)])), 5),
            "delta_alpha_pure_lat_r1": round(float(np.mean([c["retrieval_alpha_renamed_256"]["pure_latent"]["recall_at_1"] - r["retrieval_alpha_renamed_256"]["pure_latent"]["recall_at_1"] for c, r in zip(c_runs, ref_runs)])), 4),
            "delta_alpha_pure_lat_r5": round(float(np.mean([c["retrieval_alpha_renamed_256"]["pure_latent"]["recall_at_5"] - r["retrieval_alpha_renamed_256"]["pure_latent"]["recall_at_5"] for c, r in zip(c_runs, ref_runs)])), 4),
            "delta_trap40_auroc": round(float(np.mean([c["semantic_traps_40"]["test_auroc"] - r["semantic_traps_40"]["test_auroc"] for c, r in zip(c_runs, ref_runs)])), 4),
            "delta_trap_type3_auroc": round(float(np.mean([c["semantic_traps_40"]["auroc_by_type"].get("type3_authentic_swapped_proof", 0.5) - r["semantic_traps_40"]["auroc_by_type"].get("type3_authentic_swapped_proof", 0.5) for c, r in zip(c_runs, ref_runs)])), 4),
            "delta_rankme": round(float(np.mean([c["rankme"] - r["rankme"] for c, r in zip(c_runs, ref_runs)])), 2),
        }

    # 6. Phase 3: Flagship Long-Horizon Multi-Domain Scale-Up (600 steps = 4,800 examples each)
    print(f"\n--- [Phase 3 Flagship Long-Horizon Scale-Up] ({FLAGSHIP_STEPS} steps = {FLAGSHIP_STEPS*BATCH_SIZE:,} pairs each) ---", flush=True)
    ckpt_path = DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run5_qwen06b_flagship.pt"
    ckpt_infonce_path = DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run5_qwen06b_flagship_infonce_stp_p0.pt"
    flagship_specs: tuple[tuple[str, str, bool, Path | None], ...] = (
        ("Flagship_NTP_Unproj_600s", "ntp", False, None),
        ("Flagship_JEPA_VICReg_InfoNCE_STP_P0_600s", "flagship_jepa", True, ckpt_path),
        ("Flagship_JEPA_InfoNCE_STP_Trap_P0_600s", "flagship_infonce_stp", True, ckpt_infonce_path),
    )
    for f_name, f_obj, f_p0, f_ckpt in flagship_specs:
        if f_name in flagship_runs and (f_ckpt is None or f_ckpt.is_file()):
            f_res = flagship_runs[f_name]
            print(
                f"  [{f_name:40s}] [RESUMED] LeanGain={f_res['nll_lean_gain']['full']['mean']:+.4f} | "
                f"PyGain={f_res['nll_python_gain_full']['mean']:+.4f} | "
                f"WikiDrift(D0/Test)={f_res['prose_drift_d0']['mean']:+.4f}/{f_res['prose_drift_disjoint_wikitext_test']['mean']:+.4f}",
                flush=True,
            )
            continue
        f_res = train_and_evaluate_arm(
            model=model,
            tokenizer=tokenizer,
            lora_modules=lora_modules,
            p0_map=p0_map,
            v0_map=v0_map,
            arm_name=f_name,
            objective=f_obj,
            use_p0=f_p0,
            active_layers=ADAPT_LAYERS,
            seed=20261130,
            steps=FLAGSHIP_STEPS,
            lr=LR_FLAGSHIP,
            train_records=train_records,
            pred_fit_records=pred_fit_records,
            eval_lean4=eval_lean4_bank,
            eval_lean4_alpha_sigs=eval_lean4_alpha_sigs,
            eval_python=eval_python_bank,
            d0_texts=d0_texts,
            d_prose_eval_texts=d_prose_eval_texts,
            val_traps=val_traps,
            test_traps=test_traps,
            base_metrics=base_metrics,
            use_cosine_schedule=True,
            save_checkpoint_path=f_ckpt,
        )
        flagship_runs[f_name] = f_res
        print(
            f"  [{f_name:40s}] LeanGain={f_res['nll_lean_gain']['full']['mean']:+.4f} | "
            f"PyGain={f_res['nll_python_gain_full']['mean']:+.4f} | "
            f"WikiDrift(D0/Test)={f_res['prose_drift_d0']['mean']:+.4f}/{f_res['prose_drift_disjoint_wikitext_test']['mean']:+.4f} | "
            f"RankMe={f_res['rankme']:.1f} | "
            f"AlphaLatR1/R5={f_res['retrieval_alpha_renamed_256']['pure_latent']['recall_at_1']*100:.1f}%/{f_res['retrieval_alpha_renamed_256']['pure_latent']['recall_at_5']*100:.1f}% | "
            f"TrapAUROC={f_res['semantic_traps_40']['test_auroc']:.4f} (T3={f_res['semantic_traps_40']['auroc_by_type'].get('type3_authentic_swapped_proof',0):.4f}) ({f_res['elapsed_seconds']:.1f}s)",
            flush=True,
        )
        try:
            save_partial_progress_atomic(
                prog_path,
                base_summary=base_summary,
                factorial_runs=factorial_runs,
                flagship_runs=flagship_runs,
                last_completed=f"flagship:{f_name}",
            )
        except OSError:
            pass

    flagship_unproj = flagship_runs["Flagship_NTP_Unproj_600s"]
    flagship_jepa_p0 = flagship_runs["Flagship_JEPA_VICReg_InfoNCE_STP_P0_600s"]
    flagship_infonce_stp_p0 = flagship_runs["Flagship_JEPA_InfoNCE_STP_Trap_P0_600s"]

    vram_final = check_vram_guard("final")
    total_elapsed = round(time.perf_counter() - t_global, 2)

    receipt: dict[str, Any] = {
        "schema": "hivemind.jepa.run5_qwen3_06b_multidomain_factorial_receipt/1",
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_seconds": total_elapsed,
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_floor_mib": TESLA_T4_FREE_VRAM_FLOOR_MIB,
            "vram_init": vram_init,
            "vram_final": vram_final,
        },
        "model_specification": {
            "backbone": "Qwen/Qwen3-0.6B",
            "frozen_parameters": total_base_params,
            "hidden_size": int(model.config.hidden_size),
            "num_hidden_layers": int(model.config.num_hidden_layers),
            "vocab_size": int(model.config.vocab_size),
            "adapted_layers_4L": list(ADAPT_LAYERS),
            "target_modules": ["self_attn.o_proj", "mlp.down_proj"],
            "lora_rank": LORA_RANK,
            "lora_alpha": LORA_ALPHA,
            "trainable_lora_params_4L": trainable_4layer_params,
            "trainable_fraction_pct": round(100.0 * trainable_4layer_params / total_base_params, 4),
            "max_seq_len": MAX_SEQ_LEN,
            "view_seq_len": VIEW_SEQ_LEN,
            "factorial_steps_per_arm": FACTORIAL_STEPS,
            "flagship_steps_per_arm": FLAGSHIP_STEPS,
            "batch_size": BATCH_SIZE,
            "seeds": list(SEEDS),
        },
        "corpus_summary": {
            "total_deduplicated_pairs": len(all_records),
            "train_pairs": len(train_records),
            "eval_lean4_bank": len(eval_lean4_bank),
            "val_lean4_bank": len(val_lean4_bank),
            "eval_python_bank": len(eval_python_bank),
            "predictor_fit_train_pairs": len(pred_fit_records),
            "counts_by_domain": domain_counts,
            "counts_by_source": dict(sorted(counts_by_source.items())),
            "wikitext2_prose": wikitext_meta,
        },
        "p0_calibration_stats": p0_stats,
        "base_qwen3_06b_reference": base_summary,
        "factorial_3seed_summary": factorial_summary,
        "incremental_vs_ntp_p0": incremental_vs_ntp_p0,
        "factorial_per_seed_runs": factorial_runs,
        "flagship_long_horizon_600s": {
            "Flagship_NTP_Unproj_600s": flagship_unproj,
            "Flagship_JEPA_VICReg_InfoNCE_STP_P0_600s": flagship_jepa_p0,
            "Flagship_JEPA_InfoNCE_STP_Trap_P0_600s": flagship_infonce_stp_p0,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_size_bytes": ckpt_path.stat().st_size if ckpt_path.is_file() else 0,
            "checkpoint_infonce_stp_p0_path": str(ckpt_infonce_path),
            "checkpoint_infonce_stp_p0_size_bytes": (
                ckpt_infonce_path.stat().st_size if ckpt_infonce_path.is_file() else 0
            ),
        },
    }
    receipt["receipt_sha256"] = compute_payload_sha256(receipt)

    disk2_receipt = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_LEANLM_RUN5_QWEN06B_SCALEUP_RECEIPT.json"
    repo_receipt = ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_RUN5_QWEN06B_SCALEUP_RECEIPT.json"
    repo_receipt.parent.mkdir(parents=True, exist_ok=True)
    payload_str = json.dumps(receipt, indent=2, sort_keys=True)
    disk2_receipt.write_text(payload_str, encoding="utf-8")
    repo_receipt.write_text(payload_str, encoding="utf-8")

    print(
        f"\n=== [Run 5 COMPLETE] elapsed={total_elapsed:.1f}s | pairs={len(all_records):,} | "
        f"receipt_sha256={receipt['receipt_sha256']} | saved={repo_receipt} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
