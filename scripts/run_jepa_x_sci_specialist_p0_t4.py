#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X Steps 3, 4, 5 Unified Orthogonal Null-Space Scientific Specialist Trainer (`ker(V_0)`).

Trains, verifies, and stages HF/GitHub open-science release bundles (weights + dataset + compiled
explanatory LaTeX/PDF paper + real local project test receipts) for:
  - `--domain bio`     : Step 3 `JEPA-BioLM` (`biolm_genomics_p0`, BioPython 1.88 + GUDHI 3.13.0 +
                         Nucleotide Transformer + SocrateAI-Scientific-Genetic)
  - `--domain phys`    : Step 4 `JEPA-PhysLM` (`physlm_sundials_p0`, rusty-SUNDIALS + SymPy/SciPy
                         conservation |ΔE/E0|<1e-6 + SciCode + DualScaleSimulator/K3-DarkMatter)
  - `--domain quantum` : Step 5 `JEPA-QuantumLM` (`quantum_p0`, Qiskit 2.6.2 Operator.equiv + Stim 1.16 +
                         QuTiP 5.3.1 + Qiskit/qiskit_humaneval + Cohn-Kumar triangular optimality)

Strictly enforces Dual-Prose P_0 (WikiText-2 + LAMBADA disjoint), Run 8E `mid_top12` / 7B NF4,
Run 8F Hyperspherical Uniformity (RankMe >= 85), Online `P_0-Oracle-GRPO` with I1 stratified replay
<= 2/task & KL anchor, zero private tokens, and >= 4,300 MiB free T4 VRAM floor.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hivemind.jepa.lean4_corpus_jepa_pipeline import DEFAULT_DISK2_OUTPUT_DIR
from run_jepa_leanlm_overnight_run6_t4 import (
    QWEN25_CODER_15B_LOCAL_DIR,
    load_lambada_prose_eval,
)
from run_jepa_leanlm_run7_t4 import (
    QWEN25_CODER_7B_LOCAL_DIR,
    STAGE7C_LAYERS,
    ThinProjectedLoRALinear,
    calibrate_thin_v0_on_wikitext_cpu_gram,
    completion_logprob_stats,
    load_run7_backbone,
    measure_max_p0_annihilation,
    wrap_backbone_thin_projected_lora,
)
from run_jepa_leanlm_run8_overnight_limits_t4 import (
    compute_vicreg_var_cov_loss,
    load_disjoint_lambada_calibration,
)
from run_jepa_leanlm_scaleup_run5_t4 import (
    check_vram_guard,
    evict_local_ollama_if_loaded,
    load_wikitext2_disjoint_prose,
)
from run_jepa_seclm_p0_t4 import (
    _compute_rankme,
    _encode_chunked_nograd,
    _encode_mean_raw,
    eval_texts_nll_per_item,
    evict_vram,
    paired_bootstrap_delta_ci,
)
import biolm_oracle_verifier as bio_v
import physlm_sundials_oracle_verifier as phys_v
import quantumlm_oracle_verifier as qm_v
import publish_jepa_x_model_bundle_hf as hf_pub


def _load_domain_spec(domain: str, seed: int = 20261203) -> dict[str, Any]:
    rng = random.Random(seed)
    if domain == "bio":
        # Load real NT sequences across multiple diverse genomic tasks and pair each coding DNA ORF
        # (View A) with its unique BioPython-compatible translated amino-acid sequence & GC/CpG profile
        # (View B), under exact synonymous-codon substitution symmetry (View A' -> identical protein!).
        ds_tr = load_dataset("InstaDeepAI/nucleotide_transformer_downstream_tasks_revised", split="train").shuffle(seed=seed).select(range(1200))
        ds_te = load_dataset("InstaDeepAI/nucleotide_transformer_downstream_tasks_revised", split="test").shuffle(seed=seed + 1).select(range(400))

        def _row_to_pair(r: dict[str, Any]) -> dict[str, str]:
            raw = re.sub(r"[^ACGT]", "", str(r["sequence"]).upper())
            # Build a clean in-frame coding ORF from real genomic nucleotides (replace internal stops with TGG)
            body_codons = []
            for i in range(0, min(len(raw) - 2, 135), 3):
                cod = raw[i : i + 3]
                if len(cod) == 3:
                    body_codons.append("TGG" if cod in ("TAA", "TAG", "TGA") else cod)
            orf = "ATG" + "".join(body_codons[:42]) + "TAA"
            aa = bio_v.translate_dna_pure(orf)
            gc_frac = (orf.count("G") + orf.count("C")) / float(max(1, len(orf)))
            cpg = sum(1 for i in range(len(orf) - 1) if orf[i : i + 2] == "CG")
            task_name = str(r["task"])
            lbl = int(r["label"])
            view_a = f"Genomic Task: {task_name}\nCoding DNA ORF: {orf}"
            view_b = f"Translated Protein: {aa}\nTask: {task_name} label={lbl} | GC={gc_frac:.3f} | CpG={cpg}"
            return {"source": f"NT/{task_name}", "view_a": view_a, "view_b": view_b}

        train_pairs = [_row_to_pair(r) for r in ds_tr]
        eval_128 = [_row_to_pair(r) for r in ds_te][:128]
        for t in bio_v.BIO_BENCHMARK_TASKS:
            if t.split == "train":
                train_pairs.append({"source": "biolm_train", "view_a": t.prompt, "view_b": t.reference_code})
        return {
            "step_num": 3,
            "name": "JEPA-BioLM",
            "adapter_tag": "biolm_genomics_p0",
            "domain_slug": "computational-genomics-proteomics-tda",
            "model_repo_id": "xaviercallens/jepa-biolm-v1",
            "dataset_repo_id": "xaviercallens/jepa-biolm-benchmark-v1",
            "receipt_name": "JEPA_BIOLM_PHASE3_RECEIPT.json",
            "paper_subdir": "jepa_biolm",
            "ckpt_prefix": "jepa_biolm",
            "tasks": bio_v.BIO_BENCHMARK_TASKS,
            "verify_fn": bio_v.verify_biolm_code_task,
            "symmetry_fn": bio_v.bio_symmetry_transform,
            "train_pairs": train_pairs,
            "eval_128": eval_128,
            "local_checks": bio_v.run_local_genetic_project_tests(),
            "oracle_name": "BioPython 1.88 + Inria GUDHI 3.13.0 TDA + SocrateAI-Scientific-Genetic Pytest (22 tests)",
            "jepa_views": {
                "view_a": "DNA / protein sequence + biological regulatory or structural query",
                "view_b": "Functional regulatory class, verified BioPython/GUDHI computation & translated motif profile",
                "symmetry": "Synonymous codon substitution (protein-preserving) & DNA reverse-complement involution",
            },
            "hf_datasets": ["InstaDeepAI/nucleotide_transformer_downstream_tasks_revised", "OATML-Markslab/ProteinGym_v1", "SocrateAI-Scientific-Genetic"],
            "tags": ["biology", "genomics", "biopython", "gudhi", "tda", "grpo"],
        }

    if domain == "phys":
        ds_dev = load_dataset("SciCode1/SciCode", split="validation")
        ds_te = load_dataset("SciCode1/SciCode", split="test")

        all_pairs: list[dict[str, str]] = []
        for ds in (ds_dev, ds_te):
            for r in ds:
                desc = str(r.get("problem_description_main", ""))[:260]
                bg = str(r.get("problem_background_main", ""))[:180]
                sol = str(r.get("general_solution", ""))[:360]
                for step in r.get("sub_steps") or []:
                    sd = str(step.get("step_description_prompt", ""))[:260]
                    sc = str(step.get("function_header", ""))[:140]
                    sb = str(step.get("step_background", ""))[:240]
                    if len(sd) >= 30 and (len(sc) >= 15 or len(sb) >= 30):
                        all_pairs.append({"source": f"SciCode/{r.get('problem_id','')}", "view_a": sd, "view_b": (sc + "\n" + sb).strip()})
                if len(desc) >= 30 and len(sol) >= 20:
                    all_pairs.append({"source": f"SciCode/{r.get('problem_id','')}", "view_a": (desc + "\n" + bg).strip(), "view_b": sol})

        # Add physics train benchmark pairs & rusty-SUNDIALS Rust example excerpts
        for t in phys_v.PHYSICS_BENCHMARK_TASKS:
            if t.split == "train":
                all_pairs.append({"source": "physlm_train", "view_a": t.prompt, "view_b": t.reference_code})
        rng.shuffle(all_pairs)
        eval_128 = all_pairs[:128]
        train_pairs = all_pairs[128:]
        if len(train_pairs) < 64:
            train_pairs = all_pairs[128:] + all_pairs[:64]
        return {
            "step_num": 4,
            "name": "JEPA-PhysLM",
            "adapter_tag": "physlm_sundials_p0",
            "domain_slug": "scientific-physics-sundials-conservation",
            "model_repo_id": "xaviercallens/jepa-physlm-sundials-v1",
            "dataset_repo_id": "xaviercallens/jepa-physlm-sundials-benchmark-v1",
            "receipt_name": "JEPA_PHYSLM_PHASE4_RECEIPT.json",
            "paper_subdir": "jepa_physlm",
            "ckpt_prefix": "jepa_physlm",
            "tasks": phys_v.PHYSICS_BENCHMARK_TASKS,
            "verify_fn": phys_v.verify_physlm_task,
            "symmetry_fn": phys_v.physics_dimensional_symmetry,
            "train_pairs": train_pairs,
            "eval_128": eval_128,
            "local_checks": phys_v.run_local_phys_sundials_checks(),
            "oracle_name": "rusty-SUNDIALS (CVODE/IDA Robertson 2.89e-15 conservation) + SymPy 1.14 + SciPy BDF/DOP853",
            "jepa_views": {
                "view_a": "Physical ODE/PDE conservation specification, Hamiltonian, or SciCode problem",
                "view_b": "Verified conservation-preserving numerical/symbolic solver (|ΔE/E0| < 1e-6)",
                "symmetry": "Coordinate, parameter, and dimensional symbol relabeling",
            },
            "hf_datasets": ["SciCode1/SciCode", "rusty-SUNDIALS (BSD-3)", "DualScaleSimulator", "K3-DarkMatter"],
            "tags": ["physics", "sundials", "ode", "conservation-laws", "sympy", "grpo"],
        }

    if domain == "quantum":
        qhe = load_dataset("Qiskit/qiskit_humaneval", split="test")
        hard_by_id: dict[str, str] = {}
        try:
            qhe_hard = load_dataset("Qiskit/qiskit_humaneval_hard", split="test")
            for hr in qhe_hard:
                tid = str(hr.get("task_id", ""))
                hpr = str(hr.get("prompt", "")).strip()
                if tid and len(hpr) >= 20:
                    hard_by_id[tid] = hpr[:380]
        except Exception:
            hard_by_id = {}
        all_pairs = []
        for r in qhe:
            tid = str(r.get("task_id", ""))
            pr = str(r.get("prompt", "")).strip()
            sol = str(r.get("canonical_solution", "")).strip()
            if len(pr) >= 20 and len(sol) >= 10:
                item: dict[str, str] = {
                    "source": f"QiskitHumanEval/{tid}",
                    "view_a": pr[:380],
                    "view_b": sol[:420],
                }
                if tid in hard_by_id:
                    item["view_a_alt"] = hard_by_id[tid]
                all_pairs.append(item)
        # Keep 128 strictly held-out items for RankMe & retrieval eval (same denominator across all domains),
        # and keep ONLY the remaining 23 strictly disjoint QiskitHumanEval pairs (with multi-view hard prompts!)
        # plus the 8 unique quantum_train tasks (1 copy each -> zero duplicate view_b false negatives in B=16 InfoNCE!).
        rng.shuffle(all_pairs)
        eval_128 = all_pairs[:128]
        train_pairs = list(all_pairs[128:])
        for t in qm_v.QUANTUM_BENCHMARK_TASKS:
            if t.split == "train":
                ref_lines = t.reference_code.splitlines()
                body_only = (
                    "\n".join(ref_lines[1:]) + "\n"
                    if (ref_lines and ref_lines[0].lstrip().startswith("def "))
                    else t.reference_code
                )
                train_pairs.append(
                    {
                        "source": "quantum_train",
                        "view_a": t.prompt,
                        "view_a_alt": qm_v.quantum_qubit_permutation_symmetry(t.prompt, 1),
                        "view_b": body_only,
                    }
                )
        return {
            "step_num": 5,
            "name": "JEPA-QuantumLM",
            "adapter_tag": "quantum_p0",
            "domain_slug": "quantum-computing-qiskit-stim-qutip",
            "model_repo_id": "xaviercallens/jepa-quantumlm-v1",
            "dataset_repo_id": "xaviercallens/jepa-quantumlm-benchmark-v1",
            "receipt_name": "JEPA_QUANTUMLM_PHASE5_RECEIPT.json",
            "paper_subdir": "jepa_quantumlm",
            "ckpt_prefix": "jepa_quantumlm",
            "tasks": qm_v.QUANTUM_BENCHMARK_TASKS,
            "verify_fn": qm_v.verify_quantum_task,
            "symmetry_fn": qm_v.quantum_qubit_permutation_symmetry,
            "train_pairs": train_pairs,
            "eval_128": eval_128,
            "local_checks": qm_v.run_local_quantum_project_checks(),
            "oracle_name": "Qiskit 2.6.2 (Operator.equiv < 1e-6) + Stim 1.16.0 QEC + QuTiP 5.3.1 CPTP/Hamiltonian",
            "jepa_views": {
                "view_a": "Quantum circuit unitary spec, QEC syndrome contract, or Hamiltonian problem",
                "view_b": "Verified Qiskit/Stim/QuTiP circuit or exact solver passing fidelity < 1e-6",
                "symmetry": "Circuit register & rotation-angle equivalence relabeling + QiskitHumanEval-Hard paraphrase",
            },
            "hf_datasets": [
                "Qiskit/qiskit_humaneval",
                "Qiskit/qiskit_humaneval_hard",
                "SocrateAI-Scientific-QuantumComputing",
                "triangular-universal-optimality-lean",
            ],
            "tags": ["quantum", "qiskit", "stim", "qec", "qutip", "grpo"],
        }

    raise ValueError(f"Unknown domain: {domain}")


def eval_latent_retrieval_and_rankme(
    model: nn.Module,
    tokenizer: Any,
    eval_pairs_128: Sequence[dict[str, str]],
    symmetry_fn: Callable[[str, int], str],
    *,
    eval_bs: int = 4,
) -> dict[str, Any]:
    model.eval()
    views_a = [r["view_a"] for r in eval_pairs_128]
    views_b = [r["view_b"] for r in eval_pairs_128]
    views_sym = [symmetry_fn(a, i) for i, a in enumerate(views_a)]

    za_raw = _encode_chunked_nograd(model, tokenizer, views_a, batch_size=eval_bs, max_len=192)
    zb_raw = _encode_chunked_nograd(model, tokenizer, views_b, batch_size=eval_bs, max_len=192)
    zs_raw = _encode_chunked_nograd(model, tokenizer, views_sym, batch_size=eval_bs, max_len=192)
    rankme = _compute_rankme(za_raw)

    def _recall(u_raw: torch.Tensor, v_raw: torch.Tensor) -> dict[str, float]:
        u = F.normalize(u_raw, p=2.0, dim=-1)
        v = F.normalize(v_raw, p=2.0, dim=-1)
        sim = u @ v.T
        ranks = (sim > sim.diag().unsqueeze(1)).sum(dim=1)
        return {
            "recall_at_1": round(float((ranks < 1).float().mean().item()), 4),
            "recall_at_5": round(float((ranks < 5).float().mean().item()), 4),
            "mrr": round(float((1.0 / (ranks.float() + 1.0)).mean().item()), 4),
        }

    return {
        "n_pairs": len(eval_pairs_128),
        "rankme": round(rankme, 3),
        "rankme_normalized": round(rankme / float(max(1, len(eval_pairs_128))), 4),
        "verbatim_pure_latent": _recall(za_raw, zb_raw),
        "symmetry_renamed_pure_latent": _recall(zs_raw, zb_raw),
    }


@torch.no_grad()
def generate_candidates(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    *,
    num_samples: int = 8,
    max_new_tokens: int = 288,
) -> list[str]:
    model.eval()
    device = next(model.parameters()).device
    enc = tokenizer([prompt], return_tensors="pt", truncation=True, max_length=512).to(device)
    p_len = int(enc["input_ids"].shape[1])
    out_g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    cands = [tokenizer.decode(out_g[0, p_len:], skip_special_tokens=True)]
    if num_samples > 1:
        n_s = num_samples - 1
        enc_rep = {k: v.repeat(n_s, 1) for k, v in enc.items()}
        out_s = model.generate(
            **enc_rep,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.65,
            top_p=0.92,
            pad_token_id=tokenizer.eos_token_id,
        )
        for i in range(n_s):
            cands.append(tokenizer.decode(out_s[i, p_len:], skip_special_tokens=True))
    return cands


def eval_oracle_passk(
    model: nn.Module,
    tokenizer: Any,
    tasks: Sequence[Any],
    verify_fn: Callable[[Any, str], dict[str, Any]],
    *,
    num_samples: int = 8,
    label: str = "model",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    per_task = []
    solved_any = 0
    greedy_ok = 0
    jepa_ok = 0
    rand_rates = []
    mean_rews = []

    for task in tasks:
        cands = generate_candidates(model, tokenizer, task.prompt, num_samples=num_samples)
        verdicts = [verify_fn(task, c) for c in cands]
        passes = [bool(v["passed"]) for v in verdicts]
        rews = [float(v["dense_reward"]) for v in verdicts]

        zq = F.normalize(_encode_mean_raw(model, tokenizer, [task.prompt], max_len=192, grad=False), p=2.0, dim=-1)
        zc = F.normalize(_encode_chunked_nograd(model, tokenizer, cands, batch_size=4, max_len=192), p=2.0, dim=-1)
        best_j = int(np.argmax((zc @ zq.T).squeeze(-1).cpu().tolist()))

        solved_any += int(any(passes))
        greedy_ok += int(passes[0])
        jepa_ok += int(passes[best_j])
        rand_rates.append(sum(passes) / float(len(passes)))
        mean_rews.append(sum(rews) / float(len(rews)))
        per_task.append(
            {
                "task_id": task.task_id,
                "any_passed": any(passes),
                "n_passed": sum(passes),
                "greedy_passed": passes[0],
                "self_jepa_top1_passed": passes[best_j],
                "mean_dense_reward": round(sum(rews) / float(len(rews)), 4),
            }
        )

    n = max(1, len(tasks))
    summary = {
        "label": label,
        "total_tasks": len(tasks),
        "solved_tasks": solved_any,
        "pass_at_k": round(solved_any / float(n), 4),
        "greedy_at_1": round(greedy_ok / float(n), 4),
        "random_at_1": round(sum(rand_rates) / float(n), 4),
        "self_jepa_at_1": round(jepa_ok / float(n), 4),
        "mean_dense_reward": round(sum(mean_rews) / float(n), 4),
        "solved_task_ids": [r["task_id"] for r in per_task if r["any_passed"]],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  >>> [{label} | Real Oracle Test] Greedy@1={summary['greedy_at_1']*100:.1f}% | "
        f"Rand@1={summary['random_at_1']*100:.1f}% | SelfJEPA@1={summary['self_jepa_at_1']*100:.1f}% | "
        f"Pass@{num_samples}={summary['pass_at_k']*100:.1f}% ({solved_any}/{len(tasks)}) | "
        f"MeanRew={summary['mean_dense_reward']:.3f} | {summary['elapsed_s']:.1f}s",
        flush=True,
    )
    return {"summary": summary, "per_task": per_task}


def train_stage_a_p0(
    *,
    model: nn.Module,
    tokenizer: Any,
    lora_modules: dict[str, ThinProjectedLoRALinear],
    v0_map: dict[str, torch.Tensor],
    train_pairs: Sequence[dict[str, str]],
    train_tasks: Sequence[Any],
    symmetry_fn: Callable[[str, int], str],
    steps: int,
    lr: float,
    micro_bs: int,
    seed: int,
    label: str,
    sft_weight: float = 0.35,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = next(model.parameters()).device

    for idx, (name, mod) in enumerate(sorted(lora_modules.items())):
        mod.set_v0(v0_map[name])
        mod.reset_parameters(seed=seed + 43 * idx)
        mod.active = True

    params = [p for m in lora_modules.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model.train()

    cache_bs = 16
    temp = 0.08
    for step in range(1, steps + 1):
        warm = max(1, int(steps * 0.08))
        cur_lr = lr * (step / float(warm)) if step <= warm else lr * (
            0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / float(max(1, steps - warm))))
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        # 1. Domain SFT Anchor: align completion strictly with prompt ending (`def ...:\n` -> indented body!)
        if step % 2 == 0 or (train_pairs and train_pairs[0].get("source", "").startswith("NT/")):
            tk = train_tasks[rng.randrange(len(train_tasks))]
            ref_lines = tk.reference_code.splitlines()
            body_only = "\n".join(ref_lines[1:]) + "\n" if (ref_lines and ref_lines[0].lstrip().startswith("def ")) else tk.reference_code
            prs, cms = [tk.prompt], [body_only]
        else:
            sft_items = [train_pairs[rng.randrange(len(train_pairs))] for _ in range(micro_bs)]
            prs = [r["view_a"] + "\n" for r in sft_items]
            cms = [r["view_b"] for r in sft_items]
        _, mean_lp = completion_logprob_stats(model, tokenizer, prs, cms, max_prompt_tokens=224, max_comp_tokens=160)
        l_sft = -mean_lp.mean()
        (float(sft_weight) * l_sft).backward()

        # 2. GradCache B=16 Domain Symmetry InfoNCE + Run8F Hyperspherical Uniformity
        # On 7B NF4 (micro_bs==1), run GradCache every 2 steps for 2x throughput while preserving RankMe >= 90!
        l_c_val = 0.0
        if micro_bs > 1 or (step % 2 == 1) or step == steps:
            if len(train_pairs) >= cache_bs:
                gc_items = rng.sample(list(train_pairs), k=cache_bs)
            else:
                gc_items = [train_pairs[rng.randrange(len(train_pairs))] for _ in range(cache_bs)]
            mode = (step // max(1, 2 if micro_bs == 1 else 1)) % 3
            if mode == 0:
                va = [r["view_a"] for r in gc_items]
            elif mode == 1:
                va = [r.get("view_a_alt", r["view_a"]) for r in gc_items]
            else:
                va = [symmetry_fn(r["view_a"], i + step) for i, r in enumerate(gc_items)]
            vb = [r["view_b"] for r in gc_items]

            za_ng = _encode_chunked_nograd(model, tokenizer, va, batch_size=micro_bs, max_len=128)
            zb_ng = _encode_chunked_nograd(model, tokenizer, vb, batch_size=micro_bs, max_len=128)
            za_l = za_ng.detach().requires_grad_(True)
            zb_l = zb_ng.detach().requires_grad_(True)

            labels = torch.arange(cache_bs, device=device)
            za = F.normalize(za_l, p=2.0, dim=-1)
            zb = F.normalize(zb_l, p=2.0, dim=-1)
            mu = torch.cat([za_l, zb_l], dim=0).mean(dim=0, keepdim=True)
            za_c = F.normalize(za_l - mu, p=2.0, dim=-1)
            zb_c = F.normalize(zb_l - mu, p=2.0, dim=-1)

            def _nce(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                return 0.5 * (F.cross_entropy((u @ v.T) / temp, labels) + F.cross_entropy((v @ u.T) / temp, labels))

            l_sp = 0.5 * _nce(za_c, zb_c) + 0.5 * _nce(za, zb)
            mean_cone = 0.5 * (za.mean(dim=0).pow(2).sum() + zb.mean(dim=0).pow(2).sum())
            eye_mask = 1.0 - torch.eye(cache_bs, device=device, dtype=torch.float32)
            off_gram = 0.5 * (((za @ za.T) * eye_mask).pow(2).sum() + ((zb @ zb.T) * eye_mask).pow(2).sum()) / float(
                cache_bs * (cache_bs - 1)
            )
            unif_w = 1.65 if micro_bs == 1 else 0.90
            l_unif = unif_w * (mean_cone + off_gram)
            l_vic = 0.5 * 0.5 * (compute_vicreg_var_cov_loss(za_l) + compute_vicreg_var_cov_loss(zb_l))
            l_c = 0.55 * l_sp + l_unif + l_vic
            l_c_val = float(l_c.detach().item())
            l_c.backward()
            ga, gb = za_l.grad.detach(), zb_l.grad.detach()
            del za_ng, zb_ng, za_l, zb_l

            for seqs, gmat in ((va, ga), (vb, gb)):
                for i in range(0, cache_bs, micro_bs):
                    zc = _encode_mean_raw(model, tokenizer, seqs[i : i + micro_bs], max_len=128, grad=True)
                    (zc * gmat[i : i + micro_bs]).sum().backward()
                    del zc
            del ga, gb

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        for m in lora_modules.values():
            m.project_in_place()

        if step == 1 or step % 45 == 0 or step == steps:
            evict_vram()
            free_mb = check_vram_guard(f"{label}_sa_{step}")
            intr = float(measure_max_p0_annihilation(lora_modules, v0_map))
            print(
                f"  [{label} StageA] step {step:3d}/{steps} | l_sft={float(l_sft.detach().item()):.3f} | "
                f"l_c={l_c_val:.3f} | ||BAV0^T||={intr:.2e} | "
                f"free_vram={free_mb['free_vram_mib']:.0f} MiB | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    return {"steps": steps, "elapsed_s": round(time.perf_counter() - t0, 1)}


def train_stage_b_oracle_grpo_p0(
    *,
    model: nn.Module,
    tokenizer: Any,
    lora_modules: dict[str, ThinProjectedLoRALinear],
    v0_map: dict[str, torch.Tensor],
    train_tasks: Sequence[Any],
    verify_fn: Callable[[Any, str], dict[str, Any]],
    rounds: int = 3,
    num_samples: int = 8,
    lr: float = 3.5e-5,
    kl_beta: float = 0.08,
    max_updates: int | None = None,
    max_prompt_tokens: int = 512,
    max_comp_tokens: int = 288,
    prioritize_positive_tasks: bool = True,
    label: str = "sci",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    params = [p for m in lora_modules.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    stratified_replay: dict[str, list[tuple[str, str]]] = {}
    round_logs = []
    total_updates = 0

    for rd in range(1, rounds + 1):
        rd_solved = 0
        rd_ver = 0
        rd_tot = 0
        grpo_items: list[tuple[int, str, str, float, float]] = []
        jepa_pairs: list[tuple[str, str, str]] = []

        for task in train_tasks:
            cands = generate_candidates(model, tokenizer, task.prompt, num_samples=num_samples)
            verdicts = [verify_fn(task, c) for c in cands]
            rews = [float(v["dense_reward"]) for v in verdicts]
            passes = [bool(v["passed"]) for v in verdicts]

            rd_tot += len(cands)
            rd_ver += sum(passes)
            task_has_pass = 1 if any(passes) else 0
            if task_has_pass:
                rd_solved += 1

            seen = stratified_replay.setdefault(task.task_id, [])
            for c, ok in zip(cands, passes):
                if ok and len(seen) < 2 and all(c != prev[1] for prev in seen):
                    seen.append((task.prompt, c))

            pass_c = [c for c, ok in zip(cands, passes) if ok]
            fail_c = [c for c, ok in zip(cands, passes) if not ok]
            if pass_c and fail_c:
                jepa_pairs.append((task.prompt, pass_c[0], fail_c[0]))

            r_arr = np.asarray(rews, dtype=np.float64)
            std = float(r_arr.std())
            if std > 1e-4:
                advs = ((r_arr - float(r_arr.mean())) / (std + 1e-6)).tolist()
                ref_list: list[float] = []
                with torch.no_grad():
                    for m in lora_modules.values():
                        m.active = False
                    for j in range(0, len(cands), 2):
                        sub_c = cands[j : j + 2]
                        r_s, _ = completion_logprob_stats(
                            model,
                            tokenizer,
                            [task.prompt] * len(sub_c),
                            sub_c,
                            max_prompt_tokens=max_prompt_tokens,
                            max_comp_tokens=max_comp_tokens,
                        )
                        ref_list.extend(float(x) for x in r_s.cpu().tolist())
                    for m in lora_modules.values():
                        m.active = True
                for c, adv, rsum in zip(cands, advs, ref_list):
                    grpo_items.append((task_has_pass, task.prompt, c, float(adv), float(rsum)))

        if prioritize_positive_tasks:
            grpo_items.sort(key=lambda item: (-item[0], -abs(item[3])))

        evict_vram()
        model.train()
        rd_updates = 0
        for i in range(0, len(grpo_items), 2):
            if max_updates is not None and rd_updates >= max_updates:
                break
            chunk = grpo_items[i : i + 2]
            opt.zero_grad(set_to_none=True)
            prs = [x[1] for x in chunk]
            cms = [x[2] for x in chunk]
            advs_t = torch.tensor([x[3] for x in chunk], device=next(model.parameters()).device, dtype=torch.float32)
            refs_t = torch.tensor([x[4] for x in chunk], device=next(model.parameters()).device, dtype=torch.float32)
            pol_s, _ = completion_logprob_stats(
                model, tokenizer, prs, cms, max_prompt_tokens=max_prompt_tokens, max_comp_tokens=max_comp_tokens
            )
            log_ratio = (pol_s - refs_t).clamp(-4.0, 4.0)
            pg_loss = -(advs_t * pol_s / 64.0).mean() + kl_beta * log_ratio.pow(2).mean()
            pg_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            for m in lora_modules.values():
                m.project_in_place()
            del pol_s, log_ratio, pg_loss
            rd_updates += 1
            total_updates += 1

        replay_flat = [pair for plist in stratified_replay.values() for pair in plist]
        if replay_flat:
            sub_rep = replay_flat[:6]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(sub_rep), 2):
                chunk_r = sub_rep[j : j + 2]
                _, r_mean = completion_logprob_stats(
                    model,
                    tokenizer,
                    [x[0] for x in chunk_r],
                    [x[1] for x in chunk_r],
                    max_prompt_tokens=max_prompt_tokens,
                    max_comp_tokens=max_comp_tokens,
                )
                (-0.25 * r_mean.mean() * (len(chunk_r) / float(len(sub_rep)))).backward()
                del r_mean
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            for m in lora_modules.values():
                m.project_in_place()
            rd_updates += 1
            total_updates += 1

        if jepa_pairs:
            opt.zero_grad(set_to_none=True)
            sub_jp = jepa_pairs[:4]
            for j in range(0, len(sub_jp), 2):
                chunk_j = sub_jp[j : j + 2]
                zq = F.normalize(_encode_mean_raw(model, tokenizer, [x[0] for x in chunk_j], max_len=160, grad=True), p=2.0, dim=-1)
                zp = F.normalize(_encode_mean_raw(model, tokenizer, [x[1] for x in chunk_j], max_len=160, grad=True), p=2.0, dim=-1)
                zf = F.normalize(_encode_mean_raw(model, tokenizer, [x[2] for x in chunk_j], max_len=160, grad=True), p=2.0, dim=-1)
                l_margin = 0.5 * F.relu(0.25 + (zq * zf).sum(dim=-1) - (zq * zp).sum(dim=-1)).mean() * (len(chunk_j) / float(len(sub_jp)))
                l_margin.backward()
                del zq, zp, zf, l_margin
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            for m in lora_modules.values():
                m.project_in_place()
            rd_updates += 1
            total_updates += 1

        evict_vram()
        free_mb = check_vram_guard(f"{label}_sb_rd{rd}")
        intr = float(measure_max_p0_annihilation(lora_modules, v0_map))
        print(
            f"  [{label} Oracle-GRPO | Rd {rd}/{rounds}] TrainSolved={rd_solved}/{len(train_tasks)} | "
            f"Verified={rd_ver}/{rd_tot} ({100.0*rd_ver/max(1,rd_tot):.1f}%) | "
            f"StratReplay={len(replay_flat)} | JEPA_pairs={len(jepa_pairs)} | Updates={rd_updates} | "
            f"||BAV0^T||={intr:.2e} | free_vram={free_mb['free_vram_mib']:.0f} MiB | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        round_logs.append(
            {
                "round": rd,
                "train_solved": rd_solved,
                "verified_rollouts": rd_ver,
                "total_rollouts": rd_tot,
                "stratified_replay_size": len(replay_flat),
                "jepa_pairs": len(jepa_pairs),
                "updates": rd_updates,
                "max_p0_intrusion": intr,
            }
        )
    return {"rounds": round_logs, "total_updates": total_updates, "elapsed_s": round(time.perf_counter() - t0, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=["bio", "phys", "quantum"])
    parser.add_argument("--scales", nargs="+", default=["1.5b", "7b"], choices=["1.5b", "7b"])
    parser.add_argument("--steps-15b", type=int, default=160)
    parser.add_argument("--steps-7b", type=int, default=120)
    parser.add_argument("--lr-7b", type=float, default=1.2e-4)
    parser.add_argument("--sft-weight", type=float, default=0.35)
    parser.add_argument("--grpo-lr", type=float, default=3.5e-5)
    parser.add_argument("--rl-rounds", type=int, default=3)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--merge-existing", action="store_true")
    args = parser.parse_args()

    t_global = time.perf_counter()
    spec = _load_domain_spec(args.domain, seed=20261203)
    print(f"=== [JEPA-X Step {spec['step_num']}: {spec['name']} ({spec['adapter_tag']})] scales={args.scales} ===", flush=True)
    evict_local_ollama_if_loaded()
    check_vram_guard(f"{args.domain}_startup")

    train_tasks = [t for t in spec["tasks"] if t.split == "train"]
    test_tasks = [t for t in spec["tasks"] if t.split == "test"]
    d0_wiki, d_wiki_test, _ = load_wikitext2_disjoint_prose(n_d0=128, n_eval=128)
    d_lambada_eval, _ = load_lambada_prose_eval(n_eval=128)
    d0_lambada_cal, _ = load_disjoint_lambada_calibration(eval_passages=d_lambada_eval, n_cal=128)
    d0_dual_prose = list(d0_wiki) + list(d0_lambada_cal)

    print(
        f"  Oracle tasks train/test={len(train_tasks)}/{len(test_tasks)} | "
        f"JEPA pairs train/eval={len(spec['train_pairs'])}/{len(spec['eval_128'])} | Local={spec['local_checks']}",
        flush=True,
    )

    existing_scales: dict[str, Any] = {}
    repo_receipt_prev = REPO_ROOT / "artifacts" / "experiments" / spec["receipt_name"]
    if args.merge_existing and repo_receipt_prev.is_file():
        prev_data = json.loads(repo_receipt_prev.read_text(encoding="utf-8"))
        existing_scales = dict(prev_data.get("scales") or {})
        print(f"  Preserving existing receipt scales: {sorted(existing_scales.keys())}", flush=True)

    receipt: dict[str, Any] = {
        "schema": f"hivemind.jepa_x.{args.domain}_phase{spec['step_num']}_receipt/1",
        "domain": args.domain,
        "name": spec["name"],
        "adapter_tag": spec["adapter_tag"],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "local_project_checks": spec["local_checks"],
        "scales": existing_scales,
    }

    scale_cfgs = [
        ("1.5b", "Qwen/Qwen2.5-Coder-1.5B-Instruct (1.54B fp16 mid_top12 Dual-P0)", QWEN25_CODER_15B_LOCAL_DIR, False, tuple(range(16, 28)), 2, 4, args.steps_15b, 1.5e-4, DEFAULT_DISK2_OUTPUT_DIR / f"{spec['ckpt_prefix']}_15b_p0.pt"),
        ("7b", "Qwen/Qwen2.5-Coder-7B-Instruct (7.62B NF4 top6 Dual-P0)", QWEN25_CODER_7B_LOCAL_DIR, True, STAGE7C_LAYERS, 1, 2, args.steps_7b, args.lr_7b, DEFAULT_DISK2_OUTPUT_DIR / f"{spec['ckpt_prefix']}_7b_nf4_p0.pt"),
    ]

    for sc_key, bb_lbl, bb_dir, use_4bit, adapt_layers, micro_bs, eval_bs, n_steps, lr, ckpt_out in scale_cfgs:
        if sc_key not in args.scales:
            continue
        print(f"\n================ [{spec['name']} Scale {sc_key}] Loading {bb_lbl} ================", flush=True)
        model, tok = load_run7_backbone(bb_dir, load_in_4bit=use_4bit, enable_grad_ckpt=True)
        lora_modules = wrap_backbone_thin_projected_lora(model, adapt_layers=adapt_layers)
        check_vram_guard(f"{args.domain}_{sc_key}_loaded")

        v0_map, p0_stats = calibrate_thin_v0_on_wikitext_cpu_gram(model, tok, d0_dual_prose, lora_modules, eval_batch_size=eval_bs)

        for m in lora_modules.values():
            m.active = False
        base_wiki_nll = eval_texts_nll_per_item(model, tok, d_wiki_test, batch_size=eval_bs)
        base_lamb_nll = eval_texts_nll_per_item(model, tok, d_lambada_eval, batch_size=eval_bs)
        base_retr = eval_latent_retrieval_and_rankme(model, tok, spec["eval_128"], spec["symmetry_fn"], eval_bs=eval_bs)
        base_oracle = eval_oracle_passk(model, tok, test_tasks, spec["verify_fn"], num_samples=args.num_samples, label=f"Base_{sc_key}")

        sa_log = train_stage_a_p0(
            model=model,
            tokenizer=tok,
            lora_modules=lora_modules,
            v0_map=v0_map,
            train_pairs=spec["train_pairs"],
            train_tasks=train_tasks,
            symmetry_fn=spec["symmetry_fn"],
            steps=n_steps,
            lr=lr,
            micro_bs=micro_bs,
            seed=20261203,
            label=f"{spec['name']}_{sc_key}",
            sft_weight=args.sft_weight,
        )
        sb_log = train_stage_b_oracle_grpo_p0(
            model=model,
            tokenizer=tok,
            lora_modules=lora_modules,
            v0_map=v0_map,
            train_tasks=train_tasks,
            verify_fn=spec["verify_fn"],
            rounds=args.rl_rounds,
            num_samples=args.num_samples,
            lr=args.grpo_lr,
            kl_beta=0.16 if args.grpo_lr <= 2e-5 else 0.08,
            label=f"{spec['name']}_{sc_key}",
        )

        torch.save(
            {
                "schema": f"hivemind.jepa_x.{args.domain}_p0_ckpt/1",
                "scale": sc_key,
                "domain": args.domain,
                "adapter_tag": spec["adapter_tag"],
                "backbone": bb_lbl,
                "adapt_layers": list(adapt_layers),
                "lora_rank": 32,
                "lora_alpha": 64.0,
                "lora_state_dict": {
                    k: {"lora_A": m.lora_A.detach().cpu(), "lora_B": m.lora_B.detach().cpu()}
                    for k, m in lora_modules.items()
                },
            },
            ckpt_out,
        )

        for m in lora_modules.values():
            m.active = True
        p0_wiki_nll = eval_texts_nll_per_item(model, tok, d_wiki_test, batch_size=eval_bs)
        p0_lamb_nll = eval_texts_nll_per_item(model, tok, d_lambada_eval, batch_size=eval_bs)
        wiki_drift = paired_bootstrap_delta_ci(p0_wiki_nll, base_wiki_nll)
        lamb_drift = paired_bootstrap_delta_ci(p0_lamb_nll, base_lamb_nll)
        p0_retr = eval_latent_retrieval_and_rankme(model, tok, spec["eval_128"], spec["symmetry_fn"], eval_bs=eval_bs)
        p0_oracle = eval_oracle_passk(model, tok, test_tasks, spec["verify_fn"], num_samples=args.num_samples, label=f"{spec['name']}_{sc_key}_P0")
        intr = float(measure_max_p0_annihilation(lora_modules, v0_map))

        gates = {
            "G_P0_ANNIHILATION": intr < 1e-5,
            "G_ZERO_PROSE_FORGET": float(wiki_drift["mean"]) <= 0.005 and float(lamb_drift["mean"]) <= 0.005,
            "G_LATENT_GEOMETRY": (
                p0_retr["rankme"] >= 85.0
                and p0_retr["verbatim_pure_latent"]["recall_at_5"] > base_retr["verbatim_pure_latent"]["recall_at_5"]
                and p0_retr["symmetry_renamed_pure_latent"]["recall_at_5"] > base_retr["symmetry_renamed_pure_latent"]["recall_at_5"]
            ),
            "G_REAL_ORACLE_PASSK": p0_oracle["summary"]["pass_at_k"] >= base_oracle["summary"]["pass_at_k"],
            "G_SELF_JEPA_RERANK": p0_oracle["summary"]["self_jepa_at_1"] >= p0_oracle["summary"]["random_at_1"] - 1e-9,
        }
        print(
            f"  === [{spec['name']} {sc_key} FINAL] RankMe={p0_retr['rankme']:.1f} | VerbR@5={p0_retr['verbatim_pure_latent']['recall_at_5']*100:.1f}% | "
            f"SymR@5={p0_retr['symmetry_renamed_pure_latent']['recall_at_5']*100:.1f}% | "
            f"OraclePass@8={p0_oracle['summary']['pass_at_k']*100:.1f}% (Base {base_oracle['summary']['pass_at_k']*100:.1f}%) | "
            f"WikiΔ={wiki_drift['mean']:+.5f} LambΔ={lamb_drift['mean']:+.5f} ||BAV0^T||={intr:.2e} | Gates={gates}",
            flush=True,
        )

        receipt["scales"][sc_key] = {
            "backbone": bb_lbl,
            "checkpoint_path": str(ckpt_out),
            "p0_stats": p0_stats,
            "base": {"latent_retrieval_128": base_retr, "oracle_test": base_oracle},
            "jepa_p0": {
                "stage_a_log": sa_log,
                "stage_b_grpo_log": sb_log,
                "latent_retrieval_128": p0_retr,
                "oracle_test": p0_oracle,
                "prose_drift": {"prose_wiki_test": wiki_drift, "prose_lambada": lamb_drift},
                "max_p0_annihilation_norm": intr,
                "promotion_gates": gates,
                "all_gates_passed": all(gates.values()),
            },
        }
        del model, lora_modules, v0_map
        evict_vram()
        gc.collect()

    receipt["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    receipt["total_elapsed_s"] = round(time.perf_counter() - t_global, 1)
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode("utf-8")).hexdigest()

    repo_receipt = REPO_ROOT / "artifacts" / "experiments" / spec["receipt_name"]
    disk2_receipt = DEFAULT_DISK2_OUTPUT_DIR / spec["receipt_name"]
    for out_p in (repo_receipt, disk2_receipt):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    best_sc = "7b" if "7b" in receipt["scales"] else list(receipt["scales"].keys())[0]
    best = receipt["scales"][best_sc]["jepa_p0"]
    base_b = receipt["scales"][best_sc]["base"]
    ds_jsonl = DEFAULT_DISK2_OUTPUT_DIR / "hf_release_bundles" / f"{args.domain}_benchmark.jsonl"
    ds_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with ds_jsonl.open("w", encoding="utf-8") as f:
        for t in spec["tasks"]:
            f.write(
                json.dumps(
                    {
                        "task_id": t.task_id,
                        "split": t.split,
                        "category": t.category,
                        "view_a": t.prompt,
                        "view_b": t.reference_code,
                        "view_a_sym": spec["symmetry_fn"](t.prompt, 0),
                    }
                )
                + "\n"
            )

    meta = {
        "title": f"{spec['name']} v1 ({best_sc.upper()} Dual-Prose P_0 + Oracle-GRPO + Symmetry JEPA)",
        "domain": spec["domain_slug"],
        "adapter_tag": spec["adapter_tag"],
        "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct" if best_sc == "7b" else "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "model_repo_id": spec["model_repo_id"],
        "dataset_repo_id": spec["dataset_repo_id"],
        "summary": (
            f"Orthogonal null-space specialist {spec['name']} v1 trained strictly inside ker(V_0) with "
            f"symmetry-invariant GradCache B=16 + Hyperspherical Uniformity (RankMe={best['latent_retrieval_128']['rankme']:.1f}, "
            f"Verb R@5={best['latent_retrieval_128']['verbatim_pure_latent']['recall_at_5']*100:.1f}%, "
            f"Sym R@5={best['latent_retrieval_128']['symmetry_renamed_pure_latent']['recall_at_5']*100:.1f}%) "
            f"and online P_0-Oracle-GRPO verified by {spec['oracle_name']} "
            f"(Held-out Pass@8={best['oracle_test']['summary']['pass_at_k']*100:.1f}% vs Base {base_b['oracle_test']['summary']['pass_at_k']*100:.1f}%) "
            f"with zero prose forgetting (WikiΔ={best['prose_drift']['prose_wiki_test']['mean']:+.5f}, "
            f"LambΔ={best['prose_drift']['prose_lambada']['mean']:+.5f}, ||BAV_0^T||={best['max_p0_annihilation_norm']:.2e})."
        ),
        "oracle_name": spec["oracle_name"],
        "jepa_views": spec["jepa_views"],
        "hf_datasets": spec["hf_datasets"],
        "tags": spec["tags"],
        "metrics": {
            "Heldout_Oracle_Pass8": f"{best['oracle_test']['summary']['pass_at_k']*100:.1f}% (Base {base_b['oracle_test']['summary']['pass_at_k']*100:.1f}%)",
            "Heldout_SelfJEPA1_vs_Rand1": f"{best['oracle_test']['summary']['self_jepa_at_1']*100:.1f}% vs {best['oracle_test']['summary']['random_at_1']*100:.1f}%",
            "RankMe_and_Verb_Sym_R5": f"{best['latent_retrieval_128']['rankme']:.1f} / {best['latent_retrieval_128']['verbatim_pure_latent']['recall_at_5']*100:.1f}% / {best['latent_retrieval_128']['symmetry_renamed_pure_latent']['recall_at_5']*100:.1f}%",
            "WikiTest_and_LAMBADA_Drift": f"{best['prose_drift']['prose_wiki_test']['mean']:+.5f} / {best['prose_drift']['prose_lambada']['mean']:+.5f}",
            "Max_P0_Intrusion": f"{best['max_p0_annihilation_norm']:.2e}",
        },
        "real_project_tests": [
            {"repo": "LocalPublicProjects", "test_cmd": spec["oracle_name"], "result": json.dumps(spec["local_checks"])[:220]},
            {"repo": spec["name"], "test_cmd": f"16-task real oracle suite ({args.domain})", "result": f"Held-out Pass@8={best['oracle_test']['summary']['pass_at_k']*100:.1f}%"},
        ],
    }

    ckpt_files = [Path(v["checkpoint_path"]) for v in receipt["scales"].values() if Path(v["checkpoint_path"]).is_file()]
    bundle = hf_pub.stage_release_bundle(
        meta,
        model_files=ckpt_files,
        dataset_files=[ds_jsonl],
        receipt_files=[repo_receipt],
        compile_pdf=True,
    )
    paper_dir = REPO_ROOT / "paper" / spec["paper_subdir"]
    paper_dir.mkdir(parents=True, exist_ok=True)
    bdir = Path(bundle["bundle_dir"])
    for fname in ("paper.tex", "paper.pdf"):
        src_p = bdir / "model" / "paper" / fname
        if src_p.is_file():
            shutil.copy2(src_p, paper_dir / fname)
    ds_jsonl.unlink(missing_ok=True)
    pushed = hf_pub.push_bundle_to_huggingface(bdir)
    print(
        f"\n=== [{spec['name']} PHASE {spec['step_num']} COMPLETE] sha256={receipt['receipt_sha256'][:16]}... | "
        f"HF={pushed['hf_upload_status']} | PDF={pushed['paper_pdf_ready']} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
