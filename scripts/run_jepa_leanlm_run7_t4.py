#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-LeanLM Run 7: 3B–7B Null-Space Scaling (Thin-V0 P0 + NF4 QLoRA) & Token-Level CyberNative CVE DPO on Tesla T4.

Addresses the three next-horizon research questions left open by Monograph v5.0.0 (Run 6 / Run 6F):
  1. **Solving the CyberNative CVE Security Benchmark via Token-Level DPO inside P_0 (`Stage 7A`, 1.54B)**:
     Run 6F showed that global mean-pooled JEPA embeddings saturate around ~0.50 AUROC on localized
     CyberNative CVE patches (where secure `chosen` vs vulnerable `rejected` code differ by only 3–8 tokens).
     Stage 7A runs a controlled 4-way comparison on `Qwen/Qwen2.5-Coder-1.5B-Instruct`:
       - `Base_1.5B`
       - `Run7A_15B_CVE_DPO_Unproj_600s` (standard token-level DPO without P_0 — prose-forgetting control)
       - `Run7A_15B_CVE_DPO_P0_600s` (token-level CVE DPO strictly inside exact WikiText-2 P_0)
       - `Run7A_15B_Joint_InfoNCE_CVE_DPO_P0_600s` (unified multi-domain NTP + symmetric InfoNCE + token-level CVE DPO in P_0)
  2. **3.09B Scaling Law (`Stage 7B`, `Qwen/Qwen2.5-3B` fp16 + Thin-V0 P_0 + Gradient Checkpointing)**:
     Tests zero-forgetting multi-domain + CVE DPO scaling from 1.54B -> 3.09B (`layers.30..35`, `d_in=2048`),
     comparing `NTP_Unproj` vs `Joint_InfoNCE_CVE_DPO_P0` with paired 95% bootstrap CIs.
  3. **7.62B Flagship Scaling Law (`Stage 7C`, `Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4 + Thin-V0 P_0)**:
     Validates exact orthogonal null-space projection `A_proj = A - (A @ V_0^T) @ V_0` over 4-bit NF4 quantized
     frozen base weights (`layers.22..27`, `d_in=3584`) on a single 16 GB Tesla T4 while strictly enforcing the
     `>= 4,300 MiB` free VRAM headroom guard at every stage.
"""

from __future__ import annotations

import argparse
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
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hivemind.jepa.latent_jepa_wsp_critic import (  # noqa: E402
    compute_payload_sha256,
    fit_frozen_jepa_predictor_closed_form,
)
from hivemind.jepa.lean4_corpus_jepa_pipeline import (  # noqa: E402
    DEFAULT_DISK2_OUTPUT_DIR,
    TESLA_T4_FREE_VRAM_FLOOR_MIB,
    assign_deterministic_split,
)
from hivemind.jepa.nullspace_jepa_rescuer import (  # noqa: E402
    measure_rankme_and_cosine_isotropy,
)
from run_jepa_leanlm_overnight_run6_t4 import (  # noqa: E402
    ALL_DOMAINS,
    DOMAIN_WEIGHTS,
    LORA_ALPHA,
    LORA_RANK,
    MAX_SEQ_LEN,
    P0_MAX_K_RATIO,
    P0_VARIANCE_THRESHOLD,
    QWEN25_CODER_15B_LOCAL_DIR,
    _strip_code_fence,
    build_stratified_domain_pools,
    encode_mean_pool,
    eval_nll_per_item,
    eval_retrieval_metrics,
    format_run6_pair,
    harvest_run6_massive_corpus,
    is_run6_public_clean,
    load_lambada_prose_eval,
    sample_stratified_batch,
    save_progress_atomic,
)
from run_jepa_leanlm_run6f_controls_t4 import (  # noqa: E402
    eval_trap_benchmark_at_len,
)
from run_jepa_leanlm_scaleup_run5_t4 import (  # noqa: E402
    HF_HUB_ROOT,
    alpha_rename_lean4_signature,
    bootstrap_ci_95,
    build_realistic_semantic_traps,
    check_vram_guard,
    compute_auroc,
    evict_local_ollama_if_loaded,
    load_wikitext2_disjoint_prose,
    masked_mean_pool,
)

# ---------------------------------------------------------------------------
# Local Cached Snapshots & Disk-2 Run 7 Output Paths
# ---------------------------------------------------------------------------

QWEN25_3B_LOCAL_DIR = (
    HF_HUB_ROOT
    / "models--Qwen--Qwen2.5-3B"
    / "snapshots"
    / "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"
)
QWEN25_CODER_7B_LOCAL_DIR = (
    HF_HUB_ROOT
    / "models--Qwen--Qwen2.5-Coder-7B-Instruct"
    / "snapshots"
    / "c03e6d358207e414f1eca0bb1891e29f1db0e242"
)

RUN7_PROGRESS_PATH = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_LEANLM_RUN7_PROGRESS.json"
RUN7_DISK2_RECEIPT_PATH = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_LEANLM_RUN7_3B_7B_CVE_DPO_RECEIPT.json"
RUN7_REPO_RECEIPT_PATH = ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_RUN7_3B_7B_CVE_DPO_RECEIPT.json"

STAGE7A_LAYERS: tuple[int, ...] = (22, 23, 24, 25, 26, 27)  # Qwen2.5-Coder-1.5B (28L, d=1536)
STAGE7B_LAYERS: tuple[int, ...] = (30, 31, 32, 33, 34, 35)  # Qwen2.5-3B (36L, d=2048)
STAGE7C_LAYERS: tuple[int, ...] = (22, 23, 24, 25, 26, 27)  # Qwen2.5-Coder-7B-Instruct (28L, d=3584)

DPO_BETA: float = 0.10
DPO_SFT_ANCHOR: float = 0.15
DPO_MAX_PROMPT_TOKENS: int = 128
DPO_MAX_COMP_TOKENS: int = 128
INFONCE_TEMP: float = 0.07
INFONCE_WEIGHT: float = 0.25
HIRES_VIEW_SEQ_LEN: int = 256


# ---------------------------------------------------------------------------
# Thin-V0 Orthogonal Null-Space LoRA (Compatible with fp16 nn.Linear & 4-bit NF4)
# ---------------------------------------------------------------------------


class ThinProjectedLoRALinear(nn.Module):
    """Low-rank adapter with exact thin-basis orthogonal projection `A_proj = A - (A @ V_0^T) @ V_0`.

    Algebraically identical to dense `A @ P_0` where `P_0 = I - V_0^T V_0`, while cutting VRAM and
    projection FLOPs by up to 28x on 3B–7B backbones (`d_in = 2048..3584`) and wrapping both standard
    `nn.Linear` and frozen `bitsandbytes.nn.Linear4bit` NF4 layers transparently.
    """

    def __init__(self, base_layer: nn.Module, *, r: int = LORA_RANK, alpha: float = LORA_ALPHA) -> None:
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = int(getattr(base_layer, "in_features"))
        self.out_features = int(getattr(base_layer, "out_features"))
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.r)
        self.active = False

        base_dev = next(self.base.parameters()).device
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=base_dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=base_dev, dtype=torch.float32))
        self.v0: torch.Tensor | None = None
        self.reset_parameters(seed=20261201)

    def reset_parameters(self, *, seed: int = 20261201) -> None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        a_init = torch.empty((self.r, self.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5.0), generator=gen)
        with torch.no_grad():
            self.lora_A.data.copy_(a_init.to(self.lora_A.device))
            self.lora_B.data.zero_()
            self.project_in_place()

    def set_v0(self, v0: torch.Tensor | None) -> None:
        self.v0 = v0.to(device=self.lora_A.device, dtype=torch.float32) if v0 is not None else None
        self.project_in_place()

    @torch.no_grad()
    def project_in_place(self) -> None:
        if self.v0 is not None:
            self.lora_A.data.sub_((self.lora_A.data @ self.v0.T) @ self.v0)

    def effective_lora_a(self) -> torch.Tensor:
        if self.v0 is None:
            return self.lora_A
        return self.lora_A - (self.lora_A @ self.v0.T) @ self.v0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.active:
            return out
        x_f = x.to(torch.float32)
        a_eff = self.effective_lora_a()
        delta = F.linear(F.linear(x_f, a_eff), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def wrap_backbone_thin_projected_lora(
    model: nn.Module,
    *,
    adapt_layers: Sequence[int],
    lora_rank: int = LORA_RANK,
    lora_alpha: float = LORA_ALPHA,
) -> dict[str, ThinProjectedLoRALinear]:
    """Attach `ThinProjectedLoRALinear` adapters to `o_proj`, `gate_proj`, and `up_proj` on top layers."""
    lora_modules: dict[str, ThinProjectedLoRALinear] = {}
    for layer_idx in adapt_layers:
        blk = model.model.layers[int(layer_idx)]
        o_wrap = ThinProjectedLoRALinear(blk.self_attn.o_proj, r=lora_rank, alpha=lora_alpha)
        g_wrap = ThinProjectedLoRALinear(blk.mlp.gate_proj, r=lora_rank, alpha=lora_alpha)
        u_wrap = ThinProjectedLoRALinear(blk.mlp.up_proj, r=lora_rank, alpha=lora_alpha)
        blk.self_attn.o_proj = o_wrap
        blk.mlp.gate_proj = g_wrap
        blk.mlp.up_proj = u_wrap
        lora_modules[f"layers.{layer_idx}.o_proj"] = o_wrap
        lora_modules[f"layers.{layer_idx}.gate_proj"] = g_wrap
        lora_modules[f"layers.{layer_idx}.up_proj"] = u_wrap
    return lora_modules


@torch.no_grad()
def calibrate_thin_v0_on_wikitext_cpu_gram(
    model: nn.Module,
    tokenizer: Any,
    d0_texts: Sequence[str],
    lora_modules: dict[str, ThinProjectedLoRALinear],
    *,
    eval_batch_size: int = 2,
    variance_threshold: float = P0_VARIANCE_THRESHOLD,
    max_k_ratio: float = P0_MAX_K_RATIO,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    """Calibrate exact SVD basis `V_0` on D_0 with zero-VRAM CPU float64 Gram accumulation & eigendecomposition."""
    for mod in lora_modules.values():
        mod.active = False

    canonical_for: dict[str, str] = {}
    for name in lora_modules:
        if name.endswith(".up_proj"):
            sibling = name.replace(".up_proj", ".gate_proj")
            if sibling in lora_modules:
                canonical_for[name] = sibling
                continue
        canonical_for[name] = name

    unique_names = sorted(set(canonical_for.values()))
    grams_cpu: dict[str, torch.Tensor] = {
        name: torch.zeros((lora_modules[name].in_features, lora_modules[name].in_features), dtype=torch.float64)
        for name in unique_names
    }
    tok_counts: dict[str, int] = {name: 0 for name in unique_names}

    hooks = []
    for name in unique_names:
        def _make_hook(n: str):
            def _hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                x = inputs[0]
                xf = x.detach().reshape(-1, x.shape[-1]).to(device="cpu", dtype=torch.float64)
                grams_cpu[n].add_(xf.T @ xf)
                tok_counts[n] += int(xf.shape[0])
            return _hook
        hooks.append(lora_modules[name].register_forward_pre_hook(_make_hook(name)))

    model.eval()
    device = next(model.parameters()).device
    for start in range(0, len(d0_texts), eval_batch_size):
        batch_txt = list(d0_texts[start : start + eval_batch_size])
        enc = tokenizer(
            batch_txt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
        ).to(device)
        model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        del enc
    torch.cuda.empty_cache()

    for h in hooks:
        h.remove()

    v0_unique: dict[str, torch.Tensor] = {}
    stats_unique: dict[str, dict[str, Any]] = {}
    for name in unique_names:
        g_mat = grams_cpu[name]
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
        v0 = evecs[:, :k].T.contiguous().to(device=device, dtype=torch.float32)
        v0_unique[name] = v0
        stats_unique[name] = {
            "d_in": d_in,
            "k_protected": k,
            "nullspace_dim": d_in - k,
            "explained_variance_ratio": round(explained, 6),
            "calibration_tokens": tok_counts[name],
            "v0_vram_mib": round(v0.numel() * 4 / (1024 * 1024), 3),
        }

    del grams_cpu
    gc.collect()
    torch.cuda.empty_cache()

    v0_map = {name: v0_unique[canonical_for[name]] for name in lora_modules}
    stats = {name: dict(stats_unique[canonical_for[name]]) for name in lora_modules}
    return v0_map, stats


# ---------------------------------------------------------------------------
# CyberNative CVE Security DPO Dataset Loader (Strict Deterministic Split)
# ---------------------------------------------------------------------------


def load_cybernative_cve_dpo_splits(
    *,
    n_val: int = 200,
    n_test: int = 200,
    seed: int = 20261201,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Load strictly disjoint `(train, val, test)` splits from local `CyberNative/Code_Vulnerability_Security_DPO`."""
    pqs = sorted(
        glob.glob(
            str(HF_HUB_ROOT / "datasets--CyberNative--Code_Vulnerability_Security_DPO/snapshots/**/*.parquet"),
            recursive=True,
        )
    )
    if not pqs:
        raise FileNotFoundError("Missing cached CyberNative/Code_Vulnerability_Security_DPO parquet")

    tbl = pq.read_table(pqs[0], columns=["lang", "vulnerability", "question", "chosen", "rejected"])
    rows: list[dict[str, str]] = []
    seen_sha: set[str] = set()
    for i in range(tbl.num_rows):
        lang = str(tbl["lang"][i].as_py() or "code").strip()
        vuln = str(tbl["vulnerability"][i].as_py() or "").strip()
        q = str(tbl["question"][i].as_py() or "").strip()
        chosen = _strip_code_fence(str(tbl["chosen"][i].as_py() or ""))
        rejected = _strip_code_fence(str(tbl["rejected"][i].as_py() or ""))
        if len(q) < 16 or len(chosen) < 20 or len(rejected) < 20 or chosen == rejected:
            continue
        if not is_run6_public_clean(lang, vuln, q, chosen, rejected):
            continue
        q_norm = re.sub(r"\s+", " ", q)
        key = hashlib.sha256(f"{lang}|{q_norm}".encode("utf-8")).hexdigest()
        if key in seen_sha:
            continue
        seen_sha.add(key)
        prompt = f"Language: {lang}\nVulnerability Class: {vuln}\nTask: {q}\n\nSecure Implementation:\n"
        rows.append(
            {
                "item_id": f"cve_dpo_{i:05d}",
                "sig_sha256": key,
                "lang": lang,
                "vulnerability": vuln,
                "prompt": prompt,
                "chosen": chosen[:1200],
                "rejected": rejected[:1200],
            }
        )

    rng = random.Random(seed)
    # Deterministic hash order so test/val never depend on row numbering
    rows.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['sig_sha256']}".encode("utf-8")).hexdigest())
    test_split = rows[:n_test]
    val_split = rows[n_test : n_test + n_val]
    train_split = rows[n_test + n_val :]
    rng.shuffle(train_split)
    return train_split, val_split, test_split


# ---------------------------------------------------------------------------
# Exact Completion-Only Token-Level Log-Probabilities & DPO Objective
# ---------------------------------------------------------------------------


def build_prompt_completion_ids(
    tokenizer: Any,
    prompt: str,
    completion: str,
    *,
    max_prompt_tokens: int = DPO_MAX_PROMPT_TOKENS,
    max_comp_tokens: int = DPO_MAX_COMP_TOKENS,
) -> tuple[list[int], int]:
    """Encode `(prompt, completion)` returning `(full_ids, prompt_len)` with guaranteed >= 1 completion token."""
    p_ids = tokenizer.encode(prompt, add_special_tokens=True)[:max_prompt_tokens]
    if not p_ids:
        p_ids = [int(tokenizer.bos_token_id or tokenizer.eos_token_id or 0)]
    c_ids = tokenizer.encode(completion, add_special_tokens=False)[:max_comp_tokens]
    if not c_ids:
        c_ids = [int(tokenizer.eos_token_id or 0)]
    return p_ids + c_ids, len(p_ids)


def completion_logprob_stats(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    completions: Sequence[str],
    *,
    max_prompt_tokens: int = DPO_MAX_PROMPT_TOKENS,
    max_comp_tokens: int = DPO_MAX_COMP_TOKENS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(sum_logp, mean_logp)` strictly over completion tokens (prompt tokens masked out)."""
    device = next(model.parameters()).device
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    seqs: list[list[int]] = []
    p_lens: list[int] = []
    for pr, comp in zip(prompts, completions):
        f_ids, p_len = build_prompt_completion_ids(
            tokenizer, pr, comp, max_prompt_tokens=max_prompt_tokens, max_comp_tokens=max_comp_tokens
        )
        seqs.append(f_ids)
        p_lens.append(p_len)

    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    comp_mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)
    for i, (s, p_len) in enumerate(zip(seqs, p_lens)):
        L = len(s)
        input_ids[i, :L] = torch.tensor(s, dtype=torch.long, device=device)
        attn_mask[i, :L] = 1
        # Target at index t predicts input_ids[t+1]; completion starts at input index p_len -> target index p_len - 1
        start_t = max(0, p_len - 1)
        end_t = max(start_t + 1, L - 1)
        comp_mask[i, start_t:end_t] = 1.0

    out = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    logits = model.lm_head(out.last_hidden_state)[:, :-1, :].float()
    targets = input_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    sum_lp = (tok_lp * comp_mask).sum(dim=-1)
    tok_cnt = comp_mask.sum(dim=-1).clamp(min=1.0)
    mean_lp = sum_lp / tok_cnt
    return sum_lp, mean_lp


def compute_dpo_loss_from_logprobs(
    pol_chosen_sum: torch.Tensor,
    pol_rejected_sum: torch.Tensor,
    ref_chosen_sum: torch.Tensor,
    ref_rejected_sum: torch.Tensor,
    pol_chosen_mean: torch.Tensor,
    *,
    beta: float = DPO_BETA,
    sft_anchor: float = DPO_SFT_ANCHOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard DPO + small chosen-NLL anchor (RPO) for stable zero-collapse preference optimization."""
    log_ratio_chosen = pol_chosen_sum - ref_chosen_sum
    log_ratio_rejected = pol_rejected_sum - ref_rejected_sum
    margins = beta * (log_ratio_chosen - log_ratio_rejected)
    dpo_loss = -F.logsigmoid(margins).mean()
    sft_loss = (-pol_chosen_mean).mean()
    return dpo_loss + sft_anchor * sft_loss, margins.detach()


@torch.no_grad()
def precompute_cve_reference_logprobs(
    model: nn.Module,
    tokenizer: Any,
    cve_items: Sequence[dict[str, str]],
    lora_modules: dict[str, ThinProjectedLoRALinear],
    *,
    batch_size: int = 2,
) -> dict[str, list[float]]:
    """Compute frozen base reference log-probabilities (`active=False`) for held-out CVE pairs."""
    prev_states = {k: m.active for k, m in lora_modules.items()}
    for m in lora_modules.values():
        m.active = False
    model.eval()
    ref_c_sum: list[float] = []
    ref_r_sum: list[float] = []
    ref_c_mean: list[float] = []
    ref_r_mean: list[float] = []
    for start in range(0, len(cve_items), batch_size):
        sub = cve_items[start : start + batch_size]
        prs = [r["prompt"] for r in sub]
        cs, cm = completion_logprob_stats(model, tokenizer, prs, [r["chosen"] for r in sub])
        rs, rm = completion_logprob_stats(model, tokenizer, prs, [r["rejected"] for r in sub])
        ref_c_sum.extend(cs.cpu().tolist())
        ref_r_sum.extend(rs.cpu().tolist())
        ref_c_mean.extend(cm.cpu().tolist())
        ref_r_mean.extend(rm.cpu().tolist())
    for k, st in prev_states.items():
        lora_modules[k].active = st
    torch.cuda.empty_cache()
    return {
        "chosen_sum": ref_c_sum,
        "rejected_sum": ref_r_sum,
        "chosen_mean": ref_c_mean,
        "rejected_mean": ref_r_mean,
    }


@torch.no_grad()
def eval_cybernative_cve_dpo_benchmark(
    model: nn.Module,
    tokenizer: Any,
    cve_items: Sequence[dict[str, str]],
    ref_cache: dict[str, list[float]],
    *,
    beta: float = DPO_BETA,
    batch_size: int = 2,
) -> dict[str, Any]:
    """Evaluate token-level DPO security preference accuracy, implicit-reward AUROC, and length-normalized NLL gap."""
    model.eval()
    pol_c_sum: list[float] = []
    pol_r_sum: list[float] = []
    pol_c_mean: list[float] = []
    pol_r_mean: list[float] = []
    for start in range(0, len(cve_items), batch_size):
        sub = cve_items[start : start + batch_size]
        prs = [r["prompt"] for r in sub]
        cs, cm = completion_logprob_stats(model, tokenizer, prs, [r["chosen"] for r in sub])
        rs, rm = completion_logprob_stats(model, tokenizer, prs, [r["rejected"] for r in sub])
        pol_c_sum.extend(cs.cpu().tolist())
        pol_r_sum.extend(rs.cpu().tolist())
        pol_c_mean.extend(cm.cpu().tolist())
        pol_r_mean.extend(rm.cpu().tolist())
    torch.cuda.empty_cache()

    n = len(cve_items)
    # Implicit DPO reward r(x, y) = beta * (log pi(y|x) - log pi_ref(y|x))
    rew_chosen_sum = [beta * (pc - rc) for pc, rc in zip(pol_c_sum, ref_cache["chosen_sum"])]
    rew_rejected_sum = [beta * (pr - rr) for pr, rr in zip(pol_r_sum, ref_cache["rejected_sum"])]
    dpo_margins = [wc - wr for wc, wr in zip(rew_chosen_sum, rew_rejected_sum)]

    # Length-normalized log-prob gap: mean_lp(chosen) - mean_lp(rejected) = NLL(rejected) - NLL(chosen)
    raw_mean_gaps = [cm - rm for cm, rm in zip(pol_c_mean, pol_r_mean)]
    # Length-normalized DPO reward
    rew_chosen_norm = [beta * (pc - rc) for pc, rc in zip(pol_c_mean, ref_cache["chosen_mean"])]
    rew_rejected_norm = [beta * (pr - rr) for pr, rr in zip(pol_r_mean, ref_cache["rejected_mean"])]
    norm_dpo_margins = [wc - wr for wc, wr in zip(rew_chosen_norm, rew_rejected_norm)]

    dpo_pref_acc = sum(1 for m in dpo_margins if m > 0.0) / float(max(1, n))
    norm_dpo_pref_acc = sum(1 for m in norm_dpo_margins if m > 0.0) / float(max(1, n))
    raw_policy_pref_acc = sum(1 for g in raw_mean_gaps if g > 0.0) / float(max(1, n))

    # Threshold-free AUROC: can implicit reward / raw mean log-prob separate secure chosen vs vulnerable rejected?
    # Note: compute_auroc(pos_scores, neg_scores) tests P(pos > neg)
    dpo_reward_auroc = compute_auroc(rew_chosen_sum, rew_rejected_sum)
    norm_reward_auroc = compute_auroc(rew_chosen_norm, rew_rejected_norm)
    raw_logp_auroc = compute_auroc(pol_c_mean, pol_r_mean)

    return {
        "n_pairs": n,
        "dpo_pref_acc": round(dpo_pref_acc, 4),
        "norm_dpo_pref_acc": round(norm_dpo_pref_acc, 4),
        "raw_policy_pref_acc": round(raw_policy_pref_acc, 4),
        "dpo_reward_auroc": dpo_reward_auroc,
        "norm_dpo_reward_auroc": norm_reward_auroc,
        "raw_logp_auroc": raw_logp_auroc,
        "dpo_margin_ci95": bootstrap_ci_95(dpo_margins),
        "raw_nll_gap_ci95": bootstrap_ci_95(raw_mean_gaps),
        "mean_chosen_nll": round(float(-np.mean(pol_c_mean)), 5),
        "mean_rejected_nll": round(float(-np.mean(pol_r_mean)), 5),
    }


# ---------------------------------------------------------------------------
# Unified Run 7 Evaluation Suite (6 Domains + 2 Prose + L=256 Lean4 + CVE DPO)
# ---------------------------------------------------------------------------


def evaluate_run7_snapshot(
    *,
    model: nn.Module,
    tokenizer: Any,
    eval_banks: dict[str, list[dict[str, Any]]],
    eval_lean4_128: Sequence[dict[str, Any]],
    eval_lean4_alpha_128: Sequence[str],
    pred_fit_lean4: Sequence[dict[str, Any]],
    d0_texts: Sequence[str],
    d_wiki_test: Sequence[str],
    d_lambada: Sequence[str],
    lean_val_traps: Sequence[tuple[str, str, str, str]],
    lean_test_traps: Sequence[tuple[str, str, str, str]],
    cve_test: Sequence[dict[str, str]],
    cve_ref_cache: dict[str, list[float]],
    base_raw_nll: dict[str, dict[str, list[float]]] | None,
    eval_bs: int = 2,
    view_seq_len: int = HIRES_VIEW_SEQ_LEN,
) -> tuple[dict[str, Any], dict[str, dict[str, list[float]]]]:
    """Evaluate 6 domains, 2 disjoint prose banks, L=256 Lean 4 retrieval/traps, and token-level CVE DPO."""
    raw_nll: dict[str, dict[str, list[float]]] = {}
    for dom, items in eval_banks.items():
        txts = [format_run6_pair(r["view_a"], r["view_b"], r["domain"]) for r in items]
        raw_nll[dom] = eval_nll_per_item(model, tokenizer, txts, batch_size=eval_bs)

    raw_nll["prose_d0"] = eval_nll_per_item(model, tokenizer, d0_texts, batch_size=eval_bs)
    raw_nll["prose_wiki_test"] = eval_nll_per_item(model, tokenizer, d_wiki_test, batch_size=eval_bs)
    if d_lambada:
        raw_nll["prose_lambada"] = eval_nll_per_item(model, tokenizer, d_lambada, batch_size=eval_bs)

    enc_bs = max(2, eval_bs)
    z_fit_ctx = encode_mean_pool(model, tokenizer, [r["view_a"] for r in pred_fit_lean4], batch_size=enc_bs, max_length=view_seq_len)
    z_fit_tgt = encode_mean_pool(model, tokenizer, [r["view_b"] for r in pred_fit_lean4], batch_size=enc_bs, max_length=view_seq_len)
    pred_lean = fit_frozen_jepa_predictor_closed_form(z_fit_ctx, z_fit_tgt, ridge_lambda=1e-2)

    z_ev_ctx = encode_mean_pool(model, tokenizer, [r["view_a"] for r in eval_lean4_128], batch_size=enc_bs, max_length=view_seq_len)
    z_ev_alpha = encode_mean_pool(model, tokenizer, list(eval_lean4_alpha_128), batch_size=enc_bs, max_length=view_seq_len)
    z_ev_tgt = encode_mean_pool(model, tokenizer, [r["view_b"] for r in eval_lean4_128], batch_size=enc_bs, max_length=view_seq_len)
    iso = measure_rankme_and_cosine_isotropy(z_ev_ctx)
    ret_verb = eval_retrieval_metrics([r["view_a"] for r in eval_lean4_128], [r["view_b"] for r in eval_lean4_128], z_ev_ctx, z_ev_tgt, pred_lean)
    ret_alpha = eval_retrieval_metrics(eval_lean4_alpha_128, [r["view_b"] for r in eval_lean4_128], z_ev_alpha, z_ev_tgt, pred_lean)
    lean_traps = eval_trap_benchmark_at_len(
        model, tokenizer, pred_lean, lean_val_traps, lean_test_traps, view_seq_len=view_seq_len, enc_bs=enc_bs
    )
    cve_dpo_eval = eval_cybernative_cve_dpo_benchmark(
        model, tokenizer, cve_test, cve_ref_cache, beta=DPO_BETA, batch_size=eval_bs
    )

    summary: dict[str, Any] = {
        "nll_abs_by_domain": {
            dom: round(float(np.mean(raw_nll[dom]["full"])), 5) for dom in eval_banks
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
        "lean4_semantic_traps_40": lean_traps,
        "cybernative_cve_token_dpo_200": cve_dpo_eval,
    }

    if base_raw_nll is not None:
        gains: dict[str, Any] = {}
        for dom in eval_banks:
            g_full = [b - a for b, a in zip(base_raw_nll[dom]["full"], raw_nll[dom]["full"])]
            gains[dom] = bootstrap_ci_95(g_full)
        summary["nll_gain_by_domain"] = gains
        summary["mean_6domain_gain_full"] = round(float(np.mean([gains[dom]["mean"] for dom in eval_banks])), 5)
        summary["mean_lean4_gain_full"] = round(
            float(np.mean([gains[d]["mean"] for d in ("lean4_mathlib", "lean4_frontier") if d in gains])),
            5,
        )
        summary["prose_drift"] = {
            k: bootstrap_ci_95([a - b for a, b in zip(raw_nll[k]["full"], base_raw_nll[k]["full"])])
            for k in ("prose_d0", "prose_wiki_test", "prose_lambada")
            if k in raw_nll and k in base_raw_nll
        }

    return summary, raw_nll


# ---------------------------------------------------------------------------
# Run 7 Training Loop (NTP, Pure CVE-DPO, and Joint MultiDomain+InfoNCE+CVE-DPO)
# ---------------------------------------------------------------------------


def measure_max_p0_annihilation(
    lora_modules: dict[str, ThinProjectedLoRALinear],
    v0_map: dict[str, torch.Tensor],
) -> float:
    max_norm = 0.0
    with torch.no_grad():
        for name, mod in lora_modules.items():
            a_eff = mod.effective_lora_a()
            prod = (mod.scale * mod.lora_B.data) @ (a_eff @ v0_map[name].T)
            max_norm = max(max_norm, float(torch.linalg.norm(prod).item()))
    return max_norm


def train_run7_arm(
    *,
    model: nn.Module,
    tokenizer: Any,
    lora_modules: dict[str, ThinProjectedLoRALinear],
    v0_map: dict[str, torch.Tensor],
    backbone_name: str,
    arm_name: str,
    objective: str,
    use_p0: bool,
    seed: int,
    total_steps: int,
    eval_every: int,
    lr: float,
    micro_bs: int,
    grad_accum: int,
    train_records: Sequence[dict[str, Any]],
    cve_train: Sequence[dict[str, str]],
    eval_banks: dict[str, list[dict[str, Any]]],
    eval_lean4_128: Sequence[dict[str, Any]],
    eval_lean4_alpha_128: Sequence[str],
    pred_fit_lean4: Sequence[dict[str, Any]],
    d0_texts: Sequence[str],
    d_wiki_test: Sequence[str],
    d_lambada: Sequence[str],
    lean_val_traps: Sequence[tuple[str, str, str, str]],
    lean_test_traps: Sequence[tuple[str, str, str, str]],
    cve_test: Sequence[dict[str, str]],
    cve_ref_cache: dict[str, list[float]],
    base_raw_nll: dict[str, dict[str, list[float]]],
    eval_bs: int = 2,
    save_ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Train one Run 7 arm with strict Thin-V0 P_0 projection, VRAM guard, and milestone evaluations.

    Supported `objective` modes:
      - `"ntp"`                        : Multi-domain causal LM NTP only.
      - `"cve_dpo"`                    : Pure completion-only token-level DPO on CyberNative CVEs.
      - `"joint_infonce_cve_dpo"`      : Unified multi-domain NTP + symmetric InfoNCE + interleaved token-level CVE DPO.
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = next(model.parameters()).device

    for idx, (name, mod) in enumerate(sorted(lora_modules.items())):
        mod.set_v0(v0_map[name] if use_p0 else None)
        mod.reset_parameters(seed=seed + 37 * idx)
        mod.active = True

    trainable_params = [p for m in lora_modules.values() for p in (m.lora_A, m.lora_B)]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    domains, probs, pools = build_stratified_domain_pools(train_records, sattolo_derange=False, seed=seed)
    milestones: list[dict[str, Any]] = []
    peak_vram_mib = 0.0
    min_free_vram_mib = 1e9

    def _dpo_micro_step(cve_batch: Sequence[dict[str, str]], loss_scale: float) -> tuple[float, float]:
        prs = [r["prompt"] for r in cve_batch]
        chs = [r["chosen"] for r in cve_batch]
        rjs = [r["rejected"] for r in cve_batch]
        # Exact frozen reference log-probs via active=False (zero extra VRAM model copy!)
        with torch.no_grad():
            for m in lora_modules.values():
                m.active = False
            ref_cs, _ = completion_logprob_stats(model, tokenizer, prs, chs)
            ref_rs, _ = completion_logprob_stats(model, tokenizer, prs, rjs)
            for m in lora_modules.values():
                m.active = True
        pol_cs, pol_cm = completion_logprob_stats(model, tokenizer, prs, chs)
        pol_rs, _ = completion_logprob_stats(model, tokenizer, prs, rjs)
        loss, margins = compute_dpo_loss_from_logprobs(
            pol_cs, pol_rs, ref_cs, ref_rs, pol_cm, beta=DPO_BETA, sft_anchor=DPO_SFT_ANCHOR
        )
        (loss * loss_scale).backward()
        return float(loss.detach().item()), float(margins.mean().item())

    def _multidomain_micro_step(batch: Sequence[dict[str, Any]], use_infonce: bool, loss_scale: float) -> float:
        txts = [format_run6_pair(r["view_a"], r["view_b"], r["domain"]) for r in batch]
        enc = tokenizer(txts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_SEQ_LEN).to(device)
        out = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        logits = model.lm_head(out.last_hidden_state)[:, :-1, :].float()
        targets = enc["input_ids"][:, 1:]
        tmask = enc["attention_mask"][:, 1:].float()
        tok_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").reshape(
            targets.shape
        )
        ntp_loss = (tok_loss * tmask).sum() / tmask.sum().clamp(min=1.0)
        ntp_val = float(ntp_loss.detach().item())
        (ntp_loss * loss_scale).backward()
        del out, logits, tok_loss, targets, tmask, enc, ntp_loss

        infonce_val = 0.0
        if use_infonce and len(batch) >= 2:
            enc_a = tokenizer(
                [r["view_a"] for r in batch], return_tensors="pt", padding=True, truncation=True, max_length=128
            ).to(device)
            enc_b = tokenizer(
                [r["view_b"] for r in batch], return_tensors="pt", padding=True, truncation=True, max_length=128
            ).to(device)
            ha = model.model(input_ids=enc_a["input_ids"], attention_mask=enc_a["attention_mask"], use_cache=False).last_hidden_state
            hb = model.model(input_ids=enc_b["input_ids"], attention_mask=enc_b["attention_mask"], use_cache=False).last_hidden_state
            za = F.normalize(masked_mean_pool(ha, enc_a["attention_mask"]).float(), p=2.0, dim=-1)
            zb = F.normalize(masked_mean_pool(hb, enc_b["attention_mask"]).float(), p=2.0, dim=-1)
            sim = (za @ zb.T) / INFONCE_TEMP
            lbl = torch.arange(za.size(0), device=device)
            infonce = 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.T, lbl))
            infonce_val = float((INFONCE_WEIGHT * infonce).detach().item())
            (INFONCE_WEIGHT * infonce * loss_scale).backward()
            del enc_a, enc_b, ha, hb, za, zb, sim, infonce

        return ntp_val + infonce_val

    model.train()
    loss_hist: list[float] = []
    dpo_margin_hist: list[float] = []

    for step in range(1, total_steps + 1):
        # Cosine LR decay with 5% warmup
        warm = max(1, int(total_steps * 0.05))
        if step <= warm:
            cur_lr = lr * (step / float(warm))
        else:
            prog = (step - warm) / float(max(1, total_steps - warm))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for acc_i in range(grad_accum):
            if objective == "cve_dpo":
                cb = [cve_train[rng.randrange(len(cve_train))] for _ in range(micro_bs)]
                l_val, m_val = _dpo_micro_step(cb, 1.0 / float(grad_accum))
                step_loss += l_val / float(grad_accum)
                dpo_margin_hist.append(m_val)
            elif objective == "ntp":
                mb = sample_stratified_batch(rng, domains, probs, pools, micro_bs)
                l_val = _multidomain_micro_step(mb, use_infonce=False, loss_scale=1.0 / float(grad_accum))
                step_loss += l_val / float(grad_accum)
            elif objective == "joint_infonce_cve_dpo":
                # Interleave 50% multi-domain NTP+InfoNCE micro-batches and 50% CyberNative CVE token-level DPO
                if acc_i % 2 == 0:
                    mb = sample_stratified_batch(rng, domains, probs, pools, max(2, micro_bs))
                    l_val = _multidomain_micro_step(mb, use_infonce=True, loss_scale=1.0 / float(grad_accum))
                    step_loss += l_val / float(grad_accum)
                else:
                    cb = [cve_train[rng.randrange(len(cve_train))] for _ in range(micro_bs)]
                    l_val, m_val = _dpo_micro_step(cb, 1.0 / float(grad_accum))
                    step_loss += l_val / float(grad_accum)
                    dpo_margin_hist.append(m_val)
            else:
                raise ValueError(f"Unsupported objective={objective!r}")

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        if use_p0:
            for mod in lora_modules.values():
                mod.project_in_place()

        loss_hist.append(step_loss)
        if step == 1 or step % 50 == 0 or step == total_steps:
            free_b, total_b = torch.cuda.mem_get_info()
            free_mib = free_b / (1024 * 1024)
            used_mib = (total_b - free_b) / (1024 * 1024)
            peak_vram_mib = max(peak_vram_mib, used_mib)
            min_free_vram_mib = min(min_free_vram_mib, free_mib)
            if free_mib < float(TESLA_T4_FREE_VRAM_FLOOR_MIB):
                wait_start = time.monotonic()
                while free_mib < float(TESLA_T4_FREE_VRAM_FLOOR_MIB) and (time.monotonic() - wait_start) < 600.0:
                    evict_local_ollama_if_loaded()
                    torch.cuda.empty_cache()
                    free_b, total_b = torch.cuda.mem_get_info()
                    free_mib = free_b / (1024 * 1024)
                    if free_mib >= float(TESLA_T4_FREE_VRAM_FLOOR_MIB):
                        break
                    print(
                        f"  [VRAM-COOP-WAIT] {arm_name} step {step}: free={free_mib:.0f} MiB < {TESLA_T4_FREE_VRAM_FLOOR_MIB} MiB (waiting 20s for peer GPU job)...",
                        flush=True,
                    )
                    time.sleep(20.0)
            if free_mib < float(TESLA_T4_FREE_VRAM_FLOOR_MIB):
                raise RuntimeError(
                    f"VRAM guard breached on {arm_name} step {step}: free={free_mib:.0f} MiB < {TESLA_T4_FREE_VRAM_FLOOR_MIB} MiB"
                )
            if step % 100 == 0 or step == 1:
                m_str = f" dpo_margin={np.mean(dpo_margin_hist[-40:]):+.4f}" if dpo_margin_hist else ""
                print(
                    f"  [{arm_name}] step {step:4d}/{total_steps} | loss={np.mean(loss_hist[-20:]):.4f}{m_str} "
                    f"| free_vram={free_mib:.0f} MiB | {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

        if step % eval_every == 0 or step == total_steps:
            torch.cuda.empty_cache()
            snap, _ = evaluate_run7_snapshot(
                model=model,
                tokenizer=tokenizer,
                eval_banks=eval_banks,
                eval_lean4_128=eval_lean4_128,
                eval_lean4_alpha_128=eval_lean4_alpha_128,
                pred_fit_lean4=pred_fit_lean4,
                d0_texts=d0_texts,
                d_wiki_test=d_wiki_test,
                d_lambada=d_lambada,
                lean_val_traps=lean_val_traps,
                lean_test_traps=lean_test_traps,
                cve_test=cve_test,
                cve_ref_cache=cve_ref_cache,
                base_raw_nll=base_raw_nll,
                eval_bs=eval_bs,
            )
            annih = measure_max_p0_annihilation(lora_modules, v0_map)
            snap["step"] = step
            snap["elapsed_s"] = round(time.perf_counter() - t0, 1)
            snap["max_p0_annihilation_norm"] = round(annih, 8)
            milestones.append(snap)
            cve_m = snap["cybernative_cve_token_dpo_200"]
            wd = snap["prose_drift"]["prose_wiki_test"]["mean"]
            ld = snap["prose_drift"].get("prose_lambada", {}).get("mean", 0.0)
            print(
                f"  >>> [{arm_name} @ {step}s] LeanGain={snap['mean_lean4_gain_full']:+.4f} "
                f"| 6Dom={snap['mean_6domain_gain_full']:+.4f} "
                f"| WikiDrift={wd:+.4f} | LambDrift={ld:+.4f} "
                f"| CVE_DPO_Acc={cve_m['dpo_pref_acc']*100:.1f}% (Raw={cve_m['raw_policy_pref_acc']*100:.1f}%, AUROC={cve_m['dpo_reward_auroc']:.4f}) "
                f"| R@5={snap['retrieval_verbatim_256']['pure_latent']['recall_at_5']*100:.1f}% "
                f"| LeanTrapAUROC={snap['lean4_semantic_traps_40']['test_auroc']:.4f} "
                f"| ||BAV0^T||={annih:.2e}",
                flush=True,
            )
            model.train()

    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_payload = {
            "schema": "hivemind.jepa.jepa_leanlm_run7_lora_ckpt/1",
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "backbone_name": backbone_name,
            "arm_name": arm_name,
            "objective": objective,
            "use_p0": use_p0,
            "seed": seed,
            "step": total_steps,
            "lora_rank": LORA_RANK,
            "lora_alpha": LORA_ALPHA,
            "lora_state_dict": {
                name: {
                    "lora_A": mod.effective_lora_a().detach().cpu(),
                    "lora_B": mod.lora_B.detach().cpu(),
                }
                for name, mod in sorted(lora_modules.items())
            },
            "final_metrics": milestones[-1] if milestones else {},
        }
        tmp_p = save_ckpt_path.with_suffix(".pt.tmp")
        torch.save(ckpt_payload, tmp_p)
        os.replace(tmp_p, save_ckpt_path)

    return {
        "backbone_name": backbone_name,
        "arm_name": arm_name,
        "objective": objective,
        "use_p0": use_p0,
        "seed": seed,
        "total_steps": total_steps,
        "lr": lr,
        "micro_bs": micro_bs,
        "grad_accum": grad_accum,
        "peak_vram_mib": round(peak_vram_mib, 1),
        "min_free_vram_mib": round(min_free_vram_mib, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "checkpoint_path": str(save_ckpt_path) if save_ckpt_path is not None else None,
        "milestones": milestones,
        "final": milestones[-1] if milestones else {},
    }


# ---------------------------------------------------------------------------
# Backbone Loader (fp16 for 1.5B/3B, 4-bit NF4 for 7B)
# ---------------------------------------------------------------------------


def load_run7_backbone(
    model_dir: Path,
    *,
    load_in_4bit: bool = False,
    enable_grad_ckpt: bool = True,
) -> tuple[nn.Module, Any]:
    """Load local HF backbone cleanly onto Tesla T4 with optional 4-bit NF4 quantization."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    if load_in_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=True,
            quantization_config=bnb_cfg,
            device_map={"": 0},
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=True,
            dtype=torch.float16,
            device_map=None,
        ).to("cuda")

    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    if enable_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model, tok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", default=["7a", "7b", "7c"], choices=["7a", "7b", "7c"])
    parser.add_argument("--steps-7a", type=int, default=600)
    parser.add_argument("--steps-7b", type=int, default=800)
    parser.add_argument("--steps-7c", type=int, default=800)
    parser.add_argument("--steps-7c-ctrl", type=int, default=400)
    parser.add_argument("--eval-every-7a", type=int, default=300)
    parser.add_argument("--eval-every-7b", type=int, default=400)
    parser.add_argument("--eval-every-7c", type=int, default=400)
    parser.add_argument("--fresh", action="store_true", help="Ignore prior progress JSON and run from scratch.")
    args = parser.parse_args(argv)

    t_global = time.perf_counter()
    print(f"=== [JEPA-LeanLM Run 7] Starting stages={args.stages} on Tesla T4 ===", flush=True)
    evict_local_ollama_if_loaded()
    check_vram_guard("run7_startup")

    # 1. Load Run 6 110k corpus + disjoint prose + CyberNative CVE DPO splits
    all_records, _, counts_by_source = harvest_run6_massive_corpus(force_rebuild=False)
    d0_texts, d_wiki_test, wiki_meta = load_wikitext2_disjoint_prose(n_d0=128, n_eval=128)
    d_lambada, lambada_meta = load_lambada_prose_eval(n_eval=128)
    cve_train, cve_val, cve_test = load_cybernative_cve_dpo_splits(n_val=200, n_test=200, seed=20261201)
    print(
        f"  Corpus={len(all_records)} pairs | CVE DPO splits: train={len(cve_train)}, val={len(cve_val)}, test={len(cve_test)}",
        flush=True,
    )

    train_records: list[dict[str, Any]] = []
    eval_pools: dict[str, list[dict[str, Any]]] = {d: [] for d in ALL_DOMAINS}
    val_lean4: list[dict[str, Any]] = []
    for r in all_records:
        dom = r["domain"]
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
        "lean4_mathlib": eval_pools["lean4_mathlib"][:96],
        "lean4_frontier": eval_pools["lean4_frontier"][:96],
        "math_reasoning": eval_pools["math_reasoning"][:64],
        "physics_chem_sci": eval_pools["physics_chem_sci"][:64],
        "bio_genomics": eval_pools["bio_genomics"][:64],
        "code_security": eval_pools["code_security"][:64],
    }
    eval_lean4_128 = (eval_pools["lean4_mathlib"][:64] + eval_pools["lean4_frontier"][:64])[:128]
    eval_lean4_alpha_128 = [alpha_rename_lean4_signature(r["view_a"], i) for i, r in enumerate(eval_lean4_128)]
    train_lean4 = [r for r in train_records if r["domain"] in ("lean4_mathlib", "lean4_frontier")]
    rng_s.shuffle(train_lean4)
    pred_fit_lean4 = train_lean4[:384]
    lean_donors = [{**r, "domain": "lean4_proof"} for r in train_lean4[384:2400]]
    lean_val_traps = build_realistic_semantic_traps(val_lean4[:64], lean_donors[:1000], count=40, seed=20261130)
    lean_test_traps = build_realistic_semantic_traps(eval_lean4_128[:40], lean_donors[1000:], count=40, seed=20261201)

    # Resume existing Run 7 progress atomically if available
    if not args.fresh and RUN7_PROGRESS_PATH.is_file():
        progress: dict[str, Any] = json.loads(RUN7_PROGRESS_PATH.read_text(encoding="utf-8"))
        print(f"  Resumed existing Run 7 progress from {RUN7_PROGRESS_PATH}", flush=True)
    else:
        progress = {
            "schema": "hivemind.jepa.jepa_leanlm_run7_receipt/1",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "corpus_total_pairs": len(all_records),
            "cve_dpo_splits": {"train": len(cve_train), "val": len(cve_val), "test": len(cve_test)},
            "wiki_meta": wiki_meta,
            "lambada_meta": lambada_meta,
            "stages": {},
        }
        save_progress_atomic(RUN7_PROGRESS_PATH, progress)

    stage_specs = [
        (
            "7a",
            "Qwen/Qwen2.5-Coder-1.5B-Instruct (1.54B fp16)",
            QWEN25_CODER_15B_LOCAL_DIR,
            False,
            STAGE7A_LAYERS,
            2,
            4,
            4,
            [
                ("Run7A_15B_CVE_DPO_Unproj", "cve_dpo", False, args.steps_7a, args.eval_every_7a, 1.5e-4, None),
                ("Run7A_15B_CVE_DPO_P0", "cve_dpo", True, args.steps_7a, args.eval_every_7a, 1.5e-4, DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run7a_qwen25_15b_cve_dpo_p0.pt"),
                ("Run7A_15B_Joint_InfoNCE_CVE_DPO_P0", "joint_infonce_cve_dpo", True, args.steps_7a, args.eval_every_7a, 1.5e-4, DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run7a_qwen25_15b_joint_infonce_dpo_p0.pt"),
            ],
        ),
        (
            "7b",
            "Qwen/Qwen2.5-3B (3.09B fp16)",
            QWEN25_3B_LOCAL_DIR,
            False,
            STAGE7B_LAYERS,
            1,
            8,
            2,
            [
                ("Run7B_Qwen25_3B_NTP_Unproj", "ntp", False, args.steps_7b, args.eval_every_7b, 1.5e-4, None),
                ("Run7B_Qwen25_3B_Joint_InfoNCE_CVE_DPO_P0", "joint_infonce_cve_dpo", True, args.steps_7b, args.eval_every_7b, 1.5e-4, DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run7b_qwen25_3b_joint_infonce_dpo_p0.pt"),
            ],
        ),
        (
            "7c",
            "Qwen/Qwen2.5-Coder-7B-Instruct (7.62B NF4)",
            QWEN25_CODER_7B_LOCAL_DIR,
            True,
            STAGE7C_LAYERS,
            1,
            8,
            2,
            [
                ("Run7C_Qwen25_7B_NF4_Joint_InfoNCE_CVE_DPO_P0", "joint_infonce_cve_dpo", True, args.steps_7c, args.eval_every_7c, 1.2e-4, DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run7c_qwen25_7b_nf4_joint_infonce_dpo_p0.pt"),
                ("Run7C_Qwen25_7B_NF4_NTP_Unproj", "ntp", False, args.steps_7c_ctrl, args.eval_every_7c, 1.2e-4, None),
            ],
        ),
    ]

    for st_key, bb_label, bb_dir, use_4bit, adapt_layers, micro_bs, grad_accum, eval_bs, arm_specs in stage_specs:
        if st_key not in args.stages:
            continue
        stage_rec = progress["stages"].setdefault(
            st_key,
            {
                "backbone": bb_label,
                "load_in_4bit": use_4bit,
                "adapt_layers": list(adapt_layers),
                "arms": {},
            },
        )
        pending_arms = [a for a in arm_specs if a[0] not in stage_rec["arms"]]
        if not pending_arms and "base" in stage_rec:
            print(f"\n=== [Stage {st_key.upper()}] Already completed in progress JSON — skipping ===", flush=True)
            continue

        print(f"\n================ [Stage {st_key.upper()}] Loading {bb_label} ================", flush=True)
        model, tok = load_run7_backbone(bb_dir, load_in_4bit=use_4bit, enable_grad_ckpt=True)
        lora_modules = wrap_backbone_thin_projected_lora(model, adapt_layers=adapt_layers)
        free_b, total_b = torch.cuda.mem_get_info()
        print(
            f"  Loaded {bb_label} + {len(lora_modules)} ThinProjectedLoRALinear modules | "
            f"free_vram={free_b / (1024**2):.0f} / {total_b / (1024**2):.0f} MiB",
            flush=True,
        )
        check_vram_guard(f"run7_{st_key}_loaded")

        print(f"  Calibrating exact Thin-V0 P_0 on 128 WikiText-2 passages (CPU float64 Gram)...", flush=True)
        v0_map, p0_stats = calibrate_thin_v0_on_wikitext_cpu_gram(model, tok, d0_texts, lora_modules, eval_batch_size=eval_bs)
        stage_rec["p0_stats"] = p0_stats
        v0_total_mib = sum(v["v0_vram_mib"] for v in p0_stats.values())
        print(f"  Calibrated Thin-V0 P_0 (total V0 VRAM={v0_total_mib:.1f} MiB)", flush=True)

        print(f"  Precomputing exact frozen reference log-probs on 200 held-out CyberNative CVEs...", flush=True)
        cve_ref_cache = precompute_cve_reference_logprobs(model, tok, cve_test, lora_modules, batch_size=eval_bs)

        for m in lora_modules.values():
            m.active = False
        print(f"  Evaluating Base {bb_label}...", flush=True)
        base_summary, base_raw_nll = evaluate_run7_snapshot(
            model=model,
            tokenizer=tok,
            eval_banks=eval_banks,
            eval_lean4_128=eval_lean4_128,
            eval_lean4_alpha_128=eval_lean4_alpha_128,
            pred_fit_lean4=pred_fit_lean4,
            d0_texts=d0_texts,
            d_wiki_test=d_wiki_test,
            d_lambada=d_lambada,
            lean_val_traps=lean_val_traps,
            lean_test_traps=lean_test_traps,
            cve_test=cve_test,
            cve_ref_cache=cve_ref_cache,
            base_raw_nll=None,
            eval_bs=eval_bs,
        )
        stage_rec["base"] = base_summary
        save_progress_atomic(RUN7_PROGRESS_PATH, progress)
        print(
            f"  [Base {st_key.upper()}] RankMe={base_summary['rankme']} "
            f"| LeanTrapAUROC={base_summary['lean4_semantic_traps_40']['test_auroc']:.4f} "
            f"| CVE_RawPrefAcc={base_summary['cybernative_cve_token_dpo_200']['raw_policy_pref_acc']*100:.1f}% "
            f"| CVE_RawLogpAUROC={base_summary['cybernative_cve_token_dpo_200']['raw_logp_auroc']:.4f}",
            flush=True,
        )

        for arm_name, obj, use_p0, n_steps, ev_every, lr, ckpt_path in pending_arms:
            print(f"\n--- [Stage {st_key.upper()}] Training {arm_name} (obj={obj}, P0={use_p0}, steps={n_steps}) ---", flush=True)
            arm_res = train_run7_arm(
                model=model,
                tokenizer=tok,
                lora_modules=lora_modules,
                v0_map=v0_map,
                backbone_name=bb_label,
                arm_name=arm_name,
                objective=obj,
                use_p0=use_p0,
                seed=20261201,
                total_steps=n_steps,
                eval_every=ev_every,
                lr=lr,
                micro_bs=micro_bs,
                grad_accum=grad_accum,
                train_records=train_records,
                cve_train=cve_train,
                eval_banks=eval_banks,
                eval_lean4_128=eval_lean4_128,
                eval_lean4_alpha_128=eval_lean4_alpha_128,
                pred_fit_lean4=pred_fit_lean4,
                d0_texts=d0_texts,
                d_wiki_test=d_wiki_test,
                d_lambada=d_lambada,
                lean_val_traps=lean_val_traps,
                lean_test_traps=lean_test_traps,
                cve_test=cve_test,
                cve_ref_cache=cve_ref_cache,
                base_raw_nll=base_raw_nll,
                eval_bs=eval_bs,
                save_ckpt_path=ckpt_path,
            )
            stage_rec["arms"][arm_name] = arm_res
            save_progress_atomic(RUN7_PROGRESS_PATH, progress)

        del model, tok, lora_modules, v0_map, cve_ref_cache, base_raw_nll
        gc.collect()
        torch.cuda.empty_cache()

    progress["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    progress["total_elapsed_s"] = round(time.perf_counter() - t_global, 1)
    progress["receipt_sha256"] = compute_payload_sha256(progress)
    save_progress_atomic(RUN7_PROGRESS_PATH, progress)
    save_progress_atomic(RUN7_DISK2_RECEIPT_PATH, progress)
    RUN7_REPO_RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_progress_atomic(RUN7_REPO_RECEIPT_PATH, progress)
    print(f"\n=== [JEPA-LeanLM Run 7 COMPLETE] receipt={RUN7_DISK2_RECEIPT_PATH} sha256={progress['receipt_sha256'][:16]}... ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
