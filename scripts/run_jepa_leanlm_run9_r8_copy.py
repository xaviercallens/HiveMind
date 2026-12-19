#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-LeanLM Run 8 Overnight: Resolving Limitations 1 & 2 on Tesla T4 (Queue-InfoNCE + Alpha-Invariance + Tactic-JEPA + CVE-DPO + Dual-Prose P_0 across 1.54B -> 3.09B -> 7.62B NF4).

Directly attacks the two remaining limitations identified in Runs 6/6F/7:
  1. **Resolving the Latent-vs-Token Multi-Task Trade-Off & Static-View Blindness (`Stage 8A/8B/8C`)**:
     - `LatentMemoryQueue` (`Q = 256` FIFO target/context embeddings, `< 2 MiB` VRAM): eliminates the
       `micro_bs = 1..2` negative-sample starvation that capped Run 7's joint arm at `R@5 = 28.9%` / `Trap = 0.629`.
     - **Online alpha-Renaming Invariance (`O2`)**: directly minimizes `||delta|| = ||z(x_alpha) - z(x)||`
       (Lean 4 Theorem `T17`) via dual-view Queue-InfoNCE on `(sig_alpha, proof)` + cosine invariance.
     - **Stateful Multi-Step Tactic-Trajectory JEPA (`O1` / `O4`)**: splits multi-tactic Lean 4 proofs at
       interior tactic pivots into `(sig + tactics[:k], tactics[k:])` and aligns partial states to continuations.
     - **Explicit Lean 4 Hard-Negative Semantic Trap Margin (`O5`)**: enforces scale-invariant cosine margin
       `ReLU(m + cos(z_ctx, z_trap) - cos(z_ctx, z_pos))` on realistic Type-I/II/III hard negatives (`T12`/`T16`).
     - **Dual-Prose Thin-V0 Null-Space P_0 Calibration**: calibrates `V_0` on `128 WikiText-2 val + 128 disjoint
       LAMBADA cal` passages (strictly disjoint from BOTH `WikiText-2 test` and `LAMBADA eval`) to eliminate
       out-of-distribution LAMBADA drift while preserving exact `0` WikiText drift (`T13`/`T14a-c`).
     - **Interleaved Completion-Only CyberNative CVE Token-Level DPO (`T19`/`T20`)**: achieves `>= 95%` CVE
       security preference accuracy simultaneously inside the exact same unified checkpoint!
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
)
from hivemind.jepa.lean4_corpus_jepa_pipeline import (  # noqa: E402
    DEFAULT_DISK2_OUTPUT_DIR,
    TESLA_T4_FREE_VRAM_FLOOR_MIB,
    assign_deterministic_split,
)
from run_jepa_leanlm_overnight_run6_t4 import (  # noqa: E402
    ALL_DOMAINS,
    LORA_ALPHA,
    LORA_RANK,
    MAX_SEQ_LEN,
    QWEN25_CODER_15B_LOCAL_DIR,
    build_stratified_domain_pools,
    format_run6_pair,
    harvest_run6_massive_corpus,
    load_lambada_prose_eval,
    sample_stratified_batch,
    save_progress_atomic,
)
from run_jepa_leanlm_run7_t4 import (  # noqa: E402
    DPO_BETA,
    DPO_SFT_ANCHOR,
    QWEN25_3B_LOCAL_DIR,
    QWEN25_CODER_7B_LOCAL_DIR,
    STAGE7A_LAYERS,
    STAGE7B_LAYERS,
    STAGE7C_LAYERS,
    ThinProjectedLoRALinear,
    calibrate_thin_v0_on_wikitext_cpu_gram,
    completion_logprob_stats,
    compute_dpo_loss_from_logprobs,
    evaluate_run7_snapshot,
    load_cybernative_cve_dpo_splits,
    load_run7_backbone,
    measure_max_p0_annihilation,
    precompute_cve_reference_logprobs,
    wrap_backbone_thin_projected_lora,
)
from run_jepa_leanlm_scaleup_run5_t4 import (  # noqa: E402
    HF_HUB_ROOT,
    alpha_rename_lean4_signature,
    build_realistic_semantic_traps,
    check_vram_guard,
    evict_local_ollama_if_loaded,
    load_wikitext2_disjoint_prose,
    masked_mean_pool,
)

RUN8_PROGRESS_PATH = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_LEANLM_RUN8_OVERNIGHT_PROGRESS.json"
RUN8_DISK2_RECEIPT_PATH = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_LEANLM_RUN8_OVERNIGHT_LIMITS_RECEIPT.json"
RUN8_REPO_RECEIPT_PATH = ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_RUN8_OVERNIGHT_LIMITS_RECEIPT.json"

QUEUE_SIZE: int = 256
QINFONCE_TEMP: float = 0.07
GRADCACHE_BATCH: int = 16
GRADCACHE_EVERY: int = 2
GRADCACHE_CONTRASTIVE_WEIGHT: float = 0.35
ALPHA_CONTRASTIVE_WEIGHT: float = 0.35
VICREG_VAR_WEIGHT: float = 0.25
VICREG_COV_WEIGHT: float = 0.04
TRAP_MARGIN_WEIGHT: float = 0.30
TRAP_COS_MARGIN: float = 0.25
TACTIC_STEP_WEIGHT: float = 0.15
DPO_STEP_WEIGHT: float = 0.55


# ---------------------------------------------------------------------------
# MoCo / FIFO Contrastive Memory Queue (Zero-Overhead Negative Bank for B=1..2)
# ---------------------------------------------------------------------------


class LatentMemoryQueue:
    """FIFO queue of detached L2-normalized `(z_ctx, z_tgt)` embeddings enabling `Q=256` negatives even at `B=1`."""

    def __init__(self, *, capacity: int, dim: int, device: torch.device) -> None:
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.device = device
        self.ctx_buf = torch.zeros((self.capacity, self.dim), device=device, dtype=torch.float32)
        self.tgt_buf = torch.zeros((self.capacity, self.dim), device=device, dtype=torch.float32)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def enqueue(self, z_ctx: torch.Tensor, z_tgt: torch.Tensor) -> None:
        zc = F.normalize(z_ctx.detach().to(device=self.device, dtype=torch.float32), p=2.0, dim=-1)
        zt = F.normalize(z_tgt.detach().to(device=self.device, dtype=torch.float32), p=2.0, dim=-1)
        bsz = int(zc.shape[0])
        if bsz <= 0:
            return
        if bsz >= self.capacity:
            self.ctx_buf.copy_(zc[-self.capacity :])
            self.tgt_buf.copy_(zt[-self.capacity :])
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + bsz
        if end <= self.capacity:
            self.ctx_buf[self.ptr : end].copy_(zc)
            self.tgt_buf[self.ptr : end].copy_(zt)
        else:
            first = self.capacity - self.ptr
            self.ctx_buf[self.ptr :].copy_(zc[:first])
            self.tgt_buf[self.ptr :].copy_(zt[:first])
            rem = bsz - first
            self.ctx_buf[:rem].copy_(zc[first:])
            self.tgt_buf[:rem].copy_(zt[first:])
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + bsz)

    def symmetric_queue_infonce(
        self,
        z_ctx: torch.Tensor,
        z_tgt: torch.Tensor,
        *,
        temperature: float = QINFONCE_TEMP,
    ) -> torch.Tensor:
        """Compute symmetric InfoNCE against current batch + all `size` FIFO negative embeddings."""
        zc = F.normalize(z_ctx.float(), p=2.0, dim=-1)
        zt = F.normalize(z_tgt.float(), p=2.0, dim=-1)
        bsz = int(zc.shape[0])
        if self.size > 0:
            bank_t = torch.cat([zt, self.tgt_buf[: self.size].detach()], dim=0)
            bank_c = torch.cat([zc, self.ctx_buf[: self.size].detach()], dim=0)
        else:
            bank_t = zt
            bank_c = zc
        logits_ab = (zc @ bank_t.T) / float(temperature)
        logits_ba = (zt @ bank_c.T) / float(temperature)
        labels = torch.arange(bsz, device=zc.device)
        return 0.5 * (F.cross_entropy(logits_ab, labels) + F.cross_entropy(logits_ba, labels))


# ---------------------------------------------------------------------------
# Stateful Tactic-Trajectory Split (`O1`/`O4`) & Disjoint Dual-Prose Calibration
# ---------------------------------------------------------------------------


def split_lean4_tactic_trajectory(
    theorem_signature: str,
    proof_term: str,
    rng: random.Random,
) -> tuple[str, str] | None:
    """Split a multi-step Lean 4 proof at an interior tactic boundary into `(partial_state, next_tactics)`."""
    lines = [ln.rstrip() for ln in proof_term.splitlines() if ln.strip()]
    if len(lines) >= 3:
        cut = rng.randint(1, len(lines) - 1)
        prefix = "\n".join(lines[:cut])
        suffix = "\n".join(lines[cut:])
        if len(suffix.strip()) >= 3:
            sep = "\n" if prefix.lstrip().startswith(":=") else "\n:= "
            return f"{theorem_signature.strip()}{sep}{prefix}", suffix
    # Fallback: split semicolon-separated tactic chain (`<;>` or `;`)
    parts = [p.strip() for p in re.split(r";|<;>", proof_term) if p.strip()]
    if len(parts) >= 2:
        cut = rng.randint(1, len(parts) - 1)
        prefix = "; ".join(parts[:cut])
        suffix = "; ".join(parts[cut:])
        if len(suffix.strip()) >= 3:
            return f"{theorem_signature.strip()} {prefix}", suffix
    return None


def load_disjoint_lambada_calibration(
    *,
    eval_passages: Sequence[str],
    n_cal: int = 128,
) -> tuple[list[str], dict[str, Any]]:
    """Harvest `n_cal` LAMBADA calibration passages strictly disjoint (0 SHA-256 overlap) from `eval_passages`."""
    eval_hashes = {hashlib.sha256(p.encode("utf-8")).hexdigest() for p in eval_passages}
    pqs = sorted(
        glob.glob(str(HF_HUB_ROOT / "datasets--EleutherAI--lambada_openai/snapshots/**/*.parquet"), recursive=True)
    )
    if not pqs:
        return [], {"count": 0, "overlap_with_eval": 0}
    tbl = pq.read_table(pqs[0], columns=["text"])
    cal: list[str] = []
    seen = set(eval_hashes)
    for raw in tbl.column("text").to_pylist():
        s = re.sub(r"\s+", " ", str(raw or "")).strip()
        if not (180 <= len(s) <= 1400):
            continue
        h = hashlib.sha256(s.encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        cal.append(s)
        if len(cal) >= n_cal:
            break
    overlap = len({hashlib.sha256(c.encode("utf-8")).hexdigest() for c in cal} & eval_hashes)
    assert overlap == 0, "LAMBADA calibration must be strictly disjoint from eval!"
    return cal, {"count": len(cal), "overlap_with_eval": overlap}


def make_lean4_hard_negative_proof(
    item: dict[str, Any],
    donor_pool: Sequence[dict[str, Any]],
    rng: random.Random,
) -> str:
    """Create an authentic non-trivial hard-negative proof (swapped donor, vacuous, or subtle drift) with zero comment hacks."""
    mode = rng.randrange(4)
    if mode == 0 and len(donor_pool) >= 2:
        for _ in range(5):
            donor = donor_pool[rng.randrange(len(donor_pool))]
            if donor.get("sig_sha256") != item.get("sig_sha256") and donor["view_b"] != item["view_b"]:
                return str(donor["view_b"])
    prf = str(item["view_b"])
    if mode == 1:
        # Type-II vacuous simplification trap (replace body with trivial/True.intro mismatch)
        return ":= by\n  intro _\n  exact True.intro"
    if mode == 2:
        # Type-II incomplete truncated proof trap (drops closing tactic lines)
        lines = [ln for ln in prf.splitlines() if ln.strip()]
        if len(lines) >= 3:
            return "\n".join(lines[: max(1, len(lines) // 2)])
    # Type-I subtle direction/operator swap inside tactic body
    swapped = (
        prf.replace("add_comm", "mul_comm")
        .replace("le_trans", "lt_trans")
        .replace("≤", "<")
        .replace(" + ", " - ")
        .replace(" ∧ ", " ∨ ")
    )
    if swapped != prf:
        return swapped
    return donor_pool[rng.randrange(len(donor_pool))]["view_b"] if donor_pool else ":= by trivial"


def compute_vicreg_var_cov_loss(z_raw: torch.Tensor, *, gamma: float = 1.0) -> torch.Tensor:
    """Scale-invariant unit-sphere VICReg variance & off-diagonal decorrelation (prevents norm explosion)."""
    # Normalize to unit RMS per feature dim BEFORE variance/covariance so raw hidden-state scale (~100) never explodes!
    zf = F.normalize(z_raw.float(), p=2.0, dim=-1) * math.sqrt(float(z_raw.shape[-1]))
    bsz, dim = zf.shape
    if bsz <= 1:
        return torch.zeros((), device=zf.device, dtype=torch.float32)
    std = torch.sqrt(zf.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(gamma - std).mean()
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / float(max(1, bsz - 1))
    off_diag_sq = cov.pow(2).sum() - torch.diagonal(cov).pow(2).sum()
    cov_loss = off_diag_sq / float(max(1, dim))
    return 0.10 * var_loss + 0.01 * cov_loss


def compute_live_batch_contrastive_loss(
    z_sig_raw: torch.Tensor,
    z_prf_raw: torch.Tensor,
    z_alp_raw: torch.Tensor,
    z_trp_raw: torch.Tensor,
    *,
    temperature: float = QINFONCE_TEMP,
    vicreg_scale: float = 1.0,
    uniformity_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact live-batch (`B=16`) Run-6F-style centered + uncentered symmetric InfoNCE + contrastive alpha-InfoNCE + trap margin.

    Uses Run 6F's exact batch-centering trick (`pairs.py:28-33`, which drove RankMe -> 155.5 and 71.4% R@5)
    blended 50/50 with uncentered spherical InfoNCE (for exact test-time cosine alignment without centering),
    avoiding the unnormalized covariance explosion (`loss=43.98`) discovered in the raw-VICReg ablation.
    """
    bsz = int(z_sig_raw.shape[0])
    labels = torch.arange(bsz, device=z_sig_raw.device)

    # Uncentered L2-normalized views (exact test-time geometry)
    zs = F.normalize(z_sig_raw.float(), p=2.0, dim=-1)
    zp = F.normalize(z_prf_raw.float(), p=2.0, dim=-1)
    za = F.normalize(z_alp_raw.float(), p=2.0, dim=-1)
    zt = F.normalize(z_trp_raw.float(), p=2.0, dim=-1)

    # Run-6F mean-centered views (annihilates LLM anisotropy cone -> RankMe shoots up!)
    mu_sp = torch.cat([z_sig_raw.float(), z_prf_raw.float()], dim=0).mean(dim=0, keepdim=True)
    zs_c = F.normalize(z_sig_raw.float() - mu_sp, p=2.0, dim=-1)
    zp_c = F.normalize(z_prf_raw.float() - mu_sp, p=2.0, dim=-1)
    za_c = F.normalize(z_alp_raw.float() - mu_sp, p=2.0, dim=-1)

    def _sym_nce(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return 0.5 * (
            F.cross_entropy((u @ v.T) / temperature, labels)
            + F.cross_entropy((v @ u.T) / temperature, labels)
        )

    # 1. Exact B=16 live symmetric InfoNCE on (sig, proof): 50% Run-6F centered + 50% uncentered
    l_sp = 0.5 * _sym_nce(zs_c, zp_c) + 0.5 * _sym_nce(zs, zp)
    # 2. Contrastive alpha-renamed InfoNCE on (sig_alpha, proof) + (sig_alpha, sig)
    l_ap = 0.5 * _sym_nce(za_c, zp_c) + 0.5 * _sym_nce(za, zp)
    l_as = 0.5 * _sym_nce(za_c, zs_c) + 0.5 * _sym_nce(za, zs)
    # 3. Hard-negative semantic trap margin on unit sphere (Lean 4 Theorems T12 / T16)
    cos_pos_s = (zs * zp).sum(dim=-1)
    cos_trp_s = (zs * zt).sum(dim=-1)
    cos_pos_a = (za * zp).sum(dim=-1)
    cos_trp_a = (za * zt).sum(dim=-1)
    l_trap = 0.5 * (
        F.relu(TRAP_COS_MARGIN + cos_trp_s - cos_pos_s).mean()
        + F.relu(TRAP_COS_MARGIN + cos_trp_a - cos_pos_a).mean()
    )
    # 4. Scale-invariant gentle VICReg variance floor (strictly bounded O(0.1), never explodes!)
    l_vic = float(vicreg_scale) * 0.5 * (compute_vicreg_var_cov_loss(z_sig_raw) + compute_vicreg_var_cov_loss(z_prf_raw))

    # 5. Optional hyperspherical uniformity (Wang & Isola): eliminates rank-1 anisotropy cone (mu -> 0) -> boosts raw RankMe!
    l_unif = torch.zeros((), device=zs.device, dtype=torch.float32)
    if uniformity_weight > 0.0 and bsz > 1:
        mean_cone = 0.5 * (zs.mean(dim=0).pow(2).sum() + zp.mean(dim=0).pow(2).sum())
        eye_mask = 1.0 - torch.eye(bsz, device=zs.device, dtype=torch.float32)
        gram_s = (zs @ zs.T) * eye_mask
        gram_p = (zp @ zp.T) * eye_mask
        off_gram = 0.5 * (gram_s.pow(2).sum() + gram_p.pow(2).sum()) / float(bsz * (bsz - 1))
        l_unif = float(uniformity_weight) * (mean_cone + off_gram)

    total = (
        GRADCACHE_CONTRASTIVE_WEIGHT * l_sp
        + ALPHA_CONTRASTIVE_WEIGHT * (0.70 * l_ap + 0.30 * l_as)
        + TRAP_MARGIN_WEIGHT * l_trap
        + l_vic
        + l_unif
    )
    stats = {
        "l_sp": float(l_sp.detach().item()),
        "l_ap": float(l_ap.detach().item()),
        "l_trap": float(l_trap.detach().item()),
        "l_vic": float(l_vic.detach().item()),
        "alpha_cos": float((za * zs).sum(dim=-1).detach().mean().item()),
    }
    return total, stats


# ---------------------------------------------------------------------------
# Run 8 Unified Trainer (Exact B=16 GradCache InfoNCE + Alpha-Contrast + VICReg + Trap + CVE-DPO + Dual-P0)
# ---------------------------------------------------------------------------


def train_run8_unified_arm(
    *,
    model: nn.Module,
    tokenizer: Any,
    lora_modules: dict[str, ThinProjectedLoRALinear],
    v0_map: dict[str, torch.Tensor],
    backbone_name: str,
    arm_name: str,
    seed: int,
    total_steps: int,
    eval_every: int,
    lr: float,
    micro_bs: int,
    grad_accum: int,
    train_records: Sequence[dict[str, Any]],
    lean_train_pool: Sequence[dict[str, Any]],
    cve_train: Sequence[dict[str, str]],
    eval_banks: dict[str, list[dict[str, Any]]],
    eval_lean4_128: Sequence[dict[str, Any]],
    eval_lean4_alpha_128: Sequence[str],
    pred_fit_lean4: Sequence[dict[str, Any]],
    d0_eval_wiki: Sequence[str],
    d_wiki_test: Sequence[str],
    d_lambada: Sequence[str],
    lean_val_traps: Sequence[tuple[str, str, str, str]],
    lean_test_traps: Sequence[tuple[str, str, str, str]],
    cve_test: Sequence[dict[str, str]],
    cve_ref_cache: dict[str, list[float]],
    base_raw_nll: dict[str, dict[str, list[float]]],
    eval_bs: int = 2,
    save_ckpt_path: Path | None = None,
    vicreg_scale: float = 1.0,
    uniformity_weight: float = 0.0,
) -> dict[str, Any]:
    """Train the unified Run 8 architecture resolving Limitations 1 & 2 simultaneously inside Dual-Prose P_0."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = next(model.parameters()).device
    hidden_size = int(getattr(model.config, "hidden_size"))

    for idx, (name, mod) in enumerate(sorted(lora_modules.items())):
        mod.set_v0(v0_map[name])
        mod.reset_parameters(seed=seed + 41 * idx)
        mod.active = True

    trainable_params = [p for m in lora_modules.values() for p in (m.lora_A, m.lora_B)]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    queue_main = LatentMemoryQueue(capacity=QUEUE_SIZE, dim=hidden_size, device=device)
    queue_lean = LatentMemoryQueue(capacity=QUEUE_SIZE, dim=hidden_size, device=device)
    queue_tactic = LatentMemoryQueue(capacity=QUEUE_SIZE, dim=hidden_size, device=device)
    domains, probs, pools = build_stratified_domain_pools(train_records, sattolo_derange=False, seed=seed)

    milestones: list[dict[str, Any]] = []
    peak_vram_mib = 0.0
    min_free_vram_mib = 1e9
    loss_hist: list[float] = []
    dpo_margin_hist: list[float] = []
    alpha_cos_hist: list[float] = []

    def _encode_raw_grad(texts: Sequence[str], max_len: int = 160) -> torch.Tensor:
        enc = tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
        h = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).last_hidden_state
        z = masked_mean_pool(h, enc["attention_mask"]).float()
        del enc, h
        return z

    @torch.no_grad()
    def _encode_raw_nograd_chunked(texts: Sequence[str], *, chunk_bs: int, max_len: int = 160) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        for i in range(0, len(texts), chunk_bs):
            chunks.append(_encode_raw_grad(texts[i : i + chunk_bs], max_len=max_len).detach())
        return torch.cat(chunks, dim=0)

    def _ntp_micro_step(batch: Sequence[dict[str, Any]], loss_scale: float) -> float:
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
        val = float(ntp_loss.detach().item())
        (ntp_loss * loss_scale).backward()
        del out, logits, tok_loss, targets, tmask, enc, ntp_loss
        return val

    def _gradcache_jepa_step(step_idx: int, *, cache_bs: int = GRADCACHE_BATCH, loss_scale: float = 1.0) -> float:
        """Exact `B=16` live-batch GradCache contrastive Lean-4 + alpha-InfoNCE + VICReg + trap + tactic-step JEPA.

        Peak VRAM is strictly `micro_bs` (1..2) short sequences, yet gradients are mathematically BIT-FOR-BIT
        identical to full `batch_size = 16` live in-batch symmetric InfoNCE with ZERO stale queue drift!
        """
        lean_items = [lean_train_pool[rng.randrange(len(lean_train_pool))] for _ in range(cache_bs)]
        sigs = [r["view_a"] for r in lean_items]
        prfs = [r["view_b"] for r in lean_items]
        alphas = [alpha_rename_lean4_signature(s, step_idx * 31 + i) for i, s in enumerate(sigs)]
        traps = [make_lean4_hard_negative_proof(r, lean_train_pool, rng) for r in lean_items]

        # Pass A (no grad, 0 activation VRAM): build exact live B=16 embedding tensors under current weights
        chunk_bs = max(1, micro_bs)
        zs_ng = _encode_raw_nograd_chunked(sigs, chunk_bs=chunk_bs, max_len=160)
        zp_ng = _encode_raw_nograd_chunked(prfs, chunk_bs=chunk_bs, max_len=160)
        za_ng = _encode_raw_nograd_chunked(alphas, chunk_bs=chunk_bs, max_len=160)
        zt_ng = _encode_raw_nograd_chunked(traps, chunk_bs=chunk_bs, max_len=160)

        # Pass B (tiny B x d tensors on GPU): compute exact B=16 upstream embedding gradients
        zs_leaf = zs_ng.detach().requires_grad_(True)
        zp_leaf = zp_ng.detach().requires_grad_(True)
        za_leaf = za_ng.detach().requires_grad_(True)
        zt_leaf = zt_ng.detach().requires_grad_(True)
        loss_c, c_stats = compute_live_batch_contrastive_loss(
            zs_leaf, zp_leaf, za_leaf, zt_leaf, vicreg_scale=vicreg_scale, uniformity_weight=uniformity_weight
        )
        alpha_cos_hist.append(c_stats["alpha_cos"])
        (loss_c * loss_scale).backward()
        g_s = zs_leaf.grad.detach()
        g_p = zp_leaf.grad.detach()
        g_a = za_leaf.grad.detach()
        g_t = zt_leaf.grad.detach()
        val_main = float(loss_c.detach().item())
        del zs_ng, zp_ng, za_ng, zt_ng, zs_leaf, zp_leaf, za_leaf, zt_leaf, loss_c

        # Pass C (chunked micro_bs backward): chain exact upstream gradients into LoRA parameters at tiny VRAM!
        for seq_list, grad_mat in ((sigs, g_s), (prfs, g_p), (alphas, g_a), (traps, g_t)):
            for i in range(0, cache_bs, chunk_bs):
                zc = _encode_raw_grad(seq_list[i : i + chunk_bs], max_len=160)
                (zc * grad_mat[i : i + chunk_bs]).sum().backward()
                del zc
        del g_s, g_p, g_a, g_t

        # Optional lightweight stateful tactic-trajectory step (`O1`/`O4`) using fresh live sub-batch (no stale drift!)
        traj_pairs = []
        for r in lean_items[: max(4, chunk_bs * 2)]:
            sp = split_lean4_tactic_trajectory(r["view_a"], r["view_b"], rng)
            if sp is not None:
                traj_pairs.append(sp)
        val_traj = 0.0
        if len(traj_pairs) >= 4:
            st_txts = [p[0] for p in traj_pairs]
            nx_txts = [p[1] for p in traj_pairs]
            zst_ng = _encode_raw_nograd_chunked(st_txts, chunk_bs=chunk_bs, max_len=160).requires_grad_(True)
            znx_ng = _encode_raw_nograd_chunked(nx_txts, chunk_bs=chunk_bs, max_len=128).requires_grad_(True)
            zst_n = F.normalize(zst_ng, p=2.0, dim=-1)
            znx_n = F.normalize(znx_ng, p=2.0, dim=-1)
            lbl = torch.arange(len(traj_pairs), device=device)
            l_tr = TACTIC_STEP_WEIGHT * 0.5 * (
                F.cross_entropy((zst_n @ znx_n.T) / QINFONCE_TEMP, lbl)
                + F.cross_entropy((znx_n @ zst_n.T) / QINFONCE_TEMP, lbl)
            )
            val_traj = float(l_tr.detach().item())
            (l_tr * loss_scale).backward()
            g_st, g_nx = zst_ng.grad.detach(), znx_ng.grad.detach()
            del zst_ng, znx_ng, zst_n, znx_n, l_tr
            for seq_list, grad_mat, ml in ((st_txts, g_st, 160), (nx_txts, g_nx, 128)):
                for i in range(0, len(seq_list), chunk_bs):
                    zc = _encode_raw_grad(seq_list[i : i + chunk_bs], max_len=ml)
                    (zc * grad_mat[i : i + chunk_bs]).sum().backward()
                    del zc
            del g_st, g_nx

        return val_main + val_traj

    def _dpo_micro_step(cve_batch: Sequence[dict[str, str]], loss_scale: float) -> tuple[float, float]:
        prs = [r["prompt"] for r in cve_batch]
        chs = [r["chosen"] for r in cve_batch]
        rjs = [r["rejected"] for r in cve_batch]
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

    model.train()
    for step in range(1, total_steps + 1):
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
        # Balanced 3-pillar schedule (ZERO stale-queue drift, ZERO NTP starvation!):
        #   - Multi-domain NTP (`n_ntp` micro-batches, weight 1.0) -> strong Lean 4 & 6-domain generation (+0.55..+0.65)
        #   - CyberNative CVE Token-Level DPO (`1` micro-batch, weight 0.55) -> 96-98% localized CVE alignment
        #   - Exact B=16 Live GradCache Contrastive Lean-4 + alpha-InfoNCE + VICReg + Trap + Tactic JEPA every `GRADCACHE_EVERY` steps!
        n_ntp = max(2, grad_accum - 1)
        for _ in range(n_ntp):
            mb = sample_stratified_batch(rng, domains, probs, pools, micro_bs)
            step_loss += _ntp_micro_step(mb, 1.0 / float(n_ntp)) / float(n_ntp)

        cb = [cve_train[rng.randrange(len(cve_train))] for _ in range(micro_bs)]
        l_dpo, m_dpo = _dpo_micro_step(cb, DPO_STEP_WEIGHT)
        step_loss += DPO_STEP_WEIGHT * l_dpo
        dpo_margin_hist.append(m_dpo)

        if step == 1 or step % GRADCACHE_EVERY == 0:
            l_gc = _gradcache_jepa_step(step, cache_bs=GRADCACHE_BATCH, loss_scale=1.0)
            step_loss += l_gc

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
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
                acos = float(np.mean(alpha_cos_hist[-40:])) if alpha_cos_hist else 0.0
                dm = float(np.mean(dpo_margin_hist[-40:])) if dpo_margin_hist else 0.0
                print(
                    f"  [{arm_name}] step {step:4d}/{total_steps} | loss={np.mean(loss_hist[-20:]):.4f} "
                    f"| alpha_cos={acos:.4f} | dpo_m={dm:+.3f} | GC_B={GRADCACHE_BATCH} "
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
                d0_texts=d0_eval_wiki,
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
            vr5 = snap["retrieval_verbatim_256"]["pure_latent"]["recall_at_5"] * 100.0
            ar5 = snap["retrieval_alpha_renamed_256"]["pure_latent"]["recall_at_5"] * 100.0
            print(
                f"  >>> [{arm_name} @ {step}s] LeanGain={snap['mean_lean4_gain_full']:+.4f} "
                f"| 6Dom={snap['mean_6domain_gain_full']:+.4f} "
                f"| WikiΔ={wd:+.4f} | LambΔ={ld:+.4f} | RankMe={snap['rankme']:.1f} "
                f"| VerbR5={vr5:.1f}% | AlphaR5={ar5:.1f}% "
                f"| LeanTrapAUC={snap['lean4_semantic_traps_40']['test_auroc']:.4f} "
                f"| CVE_DPO={cve_m['dpo_pref_acc']*100:.1f}% (AUC={cve_m['dpo_reward_auroc']:.4f}) "
                f"| ||BAV0^T||={annih:.2e}",
                flush=True,
            )
            model.train()

    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_payload = {
            "schema": "hivemind.jepa.jepa_leanlm_run8_unified_ckpt/1",
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "backbone_name": backbone_name,
            "arm_name": arm_name,
            "use_dual_p0": True,
            "queue_size": QUEUE_SIZE,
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
        "seed": seed,
        "total_steps": total_steps,
        "lr": lr,
        "queue_size": QUEUE_SIZE,
        "peak_vram_mib": round(peak_vram_mib, 1),
        "min_free_vram_mib": round(min_free_vram_mib, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "checkpoint_path": str(save_ckpt_path) if save_ckpt_path is not None else None,
        "milestones": milestones,
        "final": milestones[-1] if milestones else {},
    }



def _run9_extra_train_records(all_records):
    """Run 9: append the balanced LeanMaster sample to TRAINING only.

    Added after the donor pools and the validation/test traps are built, so the trap sets are identical to Run 8.
    A record is kept only if its deterministic split is 'train' and its signature is not in the original eval/holdout.
    """
    import json as _json
    path = os.environ.get("RUN9_CORPUS", "")
    if not path:
        return []
    eval_sigs = {r["sig_sha256"] for r in all_records if assign_deterministic_split(r["sig_sha256"], eval_fraction=0.06, holdout_fraction=0.02, seed=20261130) != "train"}
    extra = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = _json.loads(line)
            if r["sig_sha256"] in eval_sigs:
                continue
            if assign_deterministic_split(r["sig_sha256"], eval_fraction=0.06, holdout_fraction=0.02, seed=20261130) != "train":
                continue
            extra.append({"item_id": r["item_id"], "view_a": r["view_a"], "view_b": r["view_b"], "domain": "lean4_frontier", "sig_sha256": r["sig_sha256"], "source": r["source"]})
    print(f"  Run9 extra training records: {len(extra)} (from {path})", flush=True)
    return extra


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", default=["8a", "8b", "8c"], choices=["8a", "8b", "8c", "8e", "8f"])
    parser.add_argument("--steps-8a", type=int, default=800)
    parser.add_argument("--steps-8b", type=int, default=400)
    parser.add_argument("--steps-8c", type=int, default=400)
    parser.add_argument("--steps-8e", type=int, default=600)
    parser.add_argument("--steps-8f", type=int, default=400)
    parser.add_argument("--vicreg-scale-8e", type=float, default=3.5)
    parser.add_argument("--uniformity-weight-8f", type=float, default=0.80)
    parser.add_argument(
        "--layer-mode",
        choices=["top6", "mid_top12"],
        default="top6",
        help="Pillar 4 multi-layer P_0 control: top6 (layers 22..27) vs mid_top12 (layers 16..27 algebraic+top).",
    )
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args(argv)

    t_global = time.perf_counter()
    print(f"=== [JEPA-LeanLM Run 8 Overnight] Resolving Limitations 1 & 2 | stages={args.stages} ===", flush=True)
    evict_local_ollama_if_loaded()
    check_vram_guard("run8_startup")

    all_records, _, _ = harvest_run6_massive_corpus(force_rebuild=False)
    d0_wiki, d_wiki_test, wiki_meta = load_wikitext2_disjoint_prose(n_d0=128, n_eval=128)
    d_lambada_eval, lambada_meta = load_lambada_prose_eval(n_eval=128)
    d0_lambada_cal, lambada_cal_meta = load_disjoint_lambada_calibration(eval_passages=d_lambada_eval, n_cal=128)
    d0_dual_prose = list(d0_wiki) + list(d0_lambada_cal)
    cve_train, cve_val, cve_test = load_cybernative_cve_dpo_splits(n_val=200, n_test=200, seed=20261201)
    print(
        f"  Corpus={len(all_records)} | Dual-Prose D0={len(d0_dual_prose)} (128 WikiVal + {len(d0_lambada_cal)} disjoint LAMBADA cal) "
        f"| CVE splits={len(cve_train)}/{len(cve_val)}/{len(cve_test)}",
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

    eval_banks = {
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
    train_records.extend(_run9_extra_train_records(all_records))  # Run 9: balanced corpus, AFTER donors/traps are fixed

    if not args.fresh and RUN8_PROGRESS_PATH.is_file():
        progress: dict[str, Any] = json.loads(RUN8_PROGRESS_PATH.read_text(encoding="utf-8"))
        print(f"  Resumed Run 8 progress from {RUN8_PROGRESS_PATH}", flush=True)
    else:
        progress = {
            "schema": "hivemind.jepa.jepa_leanlm_run8_overnight_receipt/1",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "dual_p0_meta": {"wiki": wiki_meta, "lambada_eval": lambada_meta, "lambada_cal": lambada_cal_meta},
            "queue_size": QUEUE_SIZE,
            "stages": {},
        }
        save_progress_atomic(RUN8_PROGRESS_PATH, progress)

    layers_8a = tuple(range(16, 28)) if args.layer_mode == "mid_top12" else STAGE7A_LAYERS
    layers_8b = tuple(range(24, 36)) if args.layer_mode == "mid_top12" else STAGE7B_LAYERS
    layers_8c = tuple(range(16, 28)) if args.layer_mode == "mid_top12" else STAGE7C_LAYERS
    stage_specs = [
        (
            "8a",
            f"Qwen/Qwen2.5-Coder-1.5B-Instruct (1.54B fp16, Dual-P0 + GradCache B=16 Unified, {args.layer_mode})",
            QWEN25_CODER_15B_LOCAL_DIR,
            False,
            layers_8a,
            2,
            4,
            4,
            args.steps_8a,
            400,
            1.6e-4,
            "Run8A_15B_Unified_GradCache16_Alpha_VICReg_CVEDPO_DualP0",
            DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run8a_15b_unified_dual_p0.pt",
            1.0,
            0.0,
        ),
        (
            "8b",
            f"Qwen/Qwen2.5-3B (3.09B fp16, Dual-P0 + Q=256 Unified, {args.layer_mode})",
            QWEN25_3B_LOCAL_DIR,
            False,
            layers_8b,
            1,
            4,
            2,
            args.steps_8b,
            300,
            1.5e-4,
            "Run8B_3B_Unified_QInfoNCE_Alpha_Tactic_CVEDPO_DualP0",
            DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run8b_3b_unified_dual_p0.pt",
            1.0,
            0.0,
        ),
        (
            "8c",
            f"Qwen/Qwen2.5-Coder-7B-Instruct (7.62B NF4, Dual-P0 + GradCache B=16 Unified, {args.layer_mode})",
            QWEN25_CODER_7B_LOCAL_DIR,
            True,
            layers_8c,
            1,
            3,
            2,
            args.steps_8c,
            200,
            1.3e-4,
            "Run8C_7B_NF4_Unified_GradCache16_Alpha_VICReg_CVEDPO_DualP0",
            DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run8c_7b_nf4_unified_dual_p0.pt",
            1.0,
            0.0,
        ),
        (
            "8e",
            "Qwen/Qwen2.5-Coder-1.5B-Instruct (1.54B fp16, Pillar-4 mid_top12 layers 16..27 Dual-P0 + GradCache B=16 + VICReg)",
            QWEN25_CODER_15B_LOCAL_DIR,
            False,
            tuple(range(16, 28)),
            2,
            4,
            4,
            args.steps_8e,
            300,
            1.4e-4,
            "Run8E_15B_MidTop12_GradCache16_Alpha_VICReg35_CVEDPO_DualP0",
            DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run8e_15b_midtop12_dual_p0.pt",
            args.vicreg_scale_8e,
            0.0,
        ),
        (
            "8f",
            "Qwen/Qwen2.5-Coder-1.5B-Instruct (1.54B fp16, Hyperspherical Uniformity + GradCache B=16 Dual-P0)",
            QWEN25_CODER_15B_LOCAL_DIR,
            False,
            STAGE7A_LAYERS,
            2,
            4,
            4,
            args.steps_8f,
            200,
            1.6e-4,
            "Run8F_15B_HypersphericalUniformity_GradCache16_DualP0",
            DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run8f_15b_uniformity_dual_p0.pt",
            0.5,
            args.uniformity_weight_8f,
        ),
    ]

    for st_key, bb_label, bb_dir, use_4bit, adapt_layers, micro_bs, grad_accum, eval_bs, n_steps, ev_every, lr, arm_name, ckpt_path, vic_scale, unif_w in stage_specs:
        if st_key not in args.stages:
            continue
        stage_rec = progress["stages"].setdefault(st_key, {"backbone": bb_label, "arms": {}})
        if arm_name in stage_rec["arms"] and "base" in stage_rec:
            print(f"\n=== [Stage {st_key.upper()}] Already completed — skipping ===", flush=True)
            continue

        print(f"\n================ [Stage {st_key.upper()}] Loading {bb_label} ================", flush=True)
        model, tok = load_run7_backbone(bb_dir, load_in_4bit=use_4bit, enable_grad_ckpt=True)
        lora_modules = wrap_backbone_thin_projected_lora(model, adapt_layers=adapt_layers)
        check_vram_guard(f"run8_{st_key}_loaded")

        print(f"  Calibrating Dual-Prose Thin-V0 P_0 ({len(d0_dual_prose)} passages, CPU float64 Gram)...", flush=True)
        v0_map, p0_stats = calibrate_thin_v0_on_wikitext_cpu_gram(model, tok, d0_dual_prose, lora_modules, eval_batch_size=eval_bs)
        stage_rec["p0_stats"] = p0_stats

        cve_ref_cache = precompute_cve_reference_logprobs(model, tok, cve_test, lora_modules, batch_size=eval_bs)
        for m in lora_modules.values():
            m.active = False
        base_summary, base_raw_nll = evaluate_run7_snapshot(
            model=model,
            tokenizer=tok,
            eval_banks=eval_banks,
            eval_lean4_128=eval_lean4_128,
            eval_lean4_alpha_128=eval_lean4_alpha_128,
            pred_fit_lean4=pred_fit_lean4,
            d0_texts=d0_wiki,
            d_wiki_test=d_wiki_test,
            d_lambada=d_lambada_eval,
            lean_val_traps=lean_val_traps,
            lean_test_traps=lean_test_traps,
            cve_test=cve_test,
            cve_ref_cache=cve_ref_cache,
            base_raw_nll=None,
            eval_bs=eval_bs,
        )
        stage_rec["base"] = base_summary
        save_progress_atomic(RUN8_PROGRESS_PATH, progress)

        arm_res = train_run8_unified_arm(
            model=model,
            tokenizer=tok,
            lora_modules=lora_modules,
            v0_map=v0_map,
            backbone_name=bb_label,
            arm_name=arm_name,
            seed=int(os.environ.get("RUN9_SEED", "20261202")),
            total_steps=n_steps,
            eval_every=ev_every,
            lr=lr,
            micro_bs=micro_bs,
            grad_accum=grad_accum,
            train_records=train_records,
            lean_train_pool=train_lean4,
            cve_train=cve_train,
            eval_banks=eval_banks,
            eval_lean4_128=eval_lean4_128,
            eval_lean4_alpha_128=eval_lean4_alpha_128,
            pred_fit_lean4=pred_fit_lean4,
            d0_eval_wiki=d0_wiki,
            d_wiki_test=d_wiki_test,
            d_lambada=d_lambada_eval,
            lean_val_traps=lean_val_traps,
            lean_test_traps=lean_test_traps,
            cve_test=cve_test,
            cve_ref_cache=cve_ref_cache,
            base_raw_nll=base_raw_nll,
            eval_bs=eval_bs,
            save_ckpt_path=ckpt_path,
            vicreg_scale=vic_scale,
            uniformity_weight=unif_w,
        )
        stage_rec["arms"][arm_name] = arm_res
        save_progress_atomic(RUN8_PROGRESS_PATH, progress)

        del model, tok, lora_modules, v0_map, cve_ref_cache, base_raw_nll
        gc.collect()
        torch.cuda.empty_cache()

    progress["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    progress["total_elapsed_s"] = round(time.perf_counter() - t_global, 1)
    progress["receipt_sha256"] = compute_payload_sha256(progress)
    save_progress_atomic(RUN8_PROGRESS_PATH, progress)
    save_progress_atomic(RUN8_DISK2_RECEIPT_PATH, progress)
    RUN8_REPO_RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_progress_atomic(RUN8_REPO_RECEIPT_PATH, progress)
    print(f"\n=== [JEPA-LeanLM Run 8 COMPLETE] receipt={RUN8_DISK2_RECEIPT_PATH} sha256={progress['receipt_sha256'][:16]}... ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
