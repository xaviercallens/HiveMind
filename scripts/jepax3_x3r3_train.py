# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X3 X3R-3 structured-token InfoNCE trainer & evaluator (RTX 2070 sm_75 FP16 + GradScaler / T4 / CPU smoke).

Compares Arms A (hard sibling-negative InfoNCE), J (prediction + SIGReg control), C (untrained),
and B5 (surface TF-IDF cosine baseline) on unseen held-out families from a JSONL of triples:
  {"family_id": str, "split": "train"|"test", "anchor_tokens": [...], "good_view_tokens": [...], "sibling_neg_tokens": [...]}
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SCHEMA = "hivemind.jepax3.x3r3_trainer_receipt/1"


class TokenVocab:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        toks = sorted({t for r in rows for k in ("anchor_tokens", "good_view_tokens", "sibling_neg_tokens") for t in r[k]})
        self.id_of = {"<PAD>": 0, "<UNK>": 1, **{t: i + 2 for i, t in enumerate(toks)}}

    def encode(self, seqs: list[list[str]], max_len: int = 96) -> torch.Tensor:
        out = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            for j, tok in enumerate(s[:max_len]):
                out[i, j] = self.id_of.get(tok, 1)
        return out


class StructuredTokenEncoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 4, layers: int = 2, max_len: int = 96) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = x.eq(0)
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        h = self.enc(self.emb(x) + self.pos(pos), src_key_padding_mask=mask)
        valid = (~mask).unsqueeze(-1).float()
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return F.normalize(self.proj(pooled), dim=-1)


def sigreg_cov_loss(z: torch.Tensor) -> torch.Tensor:
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, z.size(0) - 1)
    off = cov - torch.diag(torch.diag(cov))
    var = F.relu(1.0 - torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)).mean()
    return var + off.pow(2).mean()


def rankme_and_dead_dims(z_np: np.ndarray) -> tuple[float, float]:
    zc = z_np - z_np.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = s / max(1e-12, float(s.sum()))
    p = p[p > 1e-12]
    rankme = float(math.exp(-float((p * np.log(p)).sum())))
    dead_pct = float(100.0 * (zc.std(axis=0) < 1e-4).mean())
    return round(rankme / max(1, z_np.shape[1]), 4), round(dead_pct, 2)


def b5_surface_r1(test_rows: list[dict[str, Any]]) -> list[float]:
    docs = [r[k] for r in test_rows for k in ("anchor_tokens", "good_view_tokens", "sibling_neg_tokens")]
    df = Counter(t for d in docs for t in set(d))
    n_docs = len(docs)

    def vec(toks: list[str]) -> dict[str, float]:
        tf = Counter(toks)
        v = {t: c * math.log((1 + n_docs) / (1 + df[t])) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def cos(a: dict[str, float], b: dict[str, float]) -> float:
        return sum(a[k] * b[k] for k in a if k in b)

    cands = [vec(r["good_view_tokens"]) for r in test_rows] + [vec(r["sibling_neg_tokens"]) for r in test_rows]
    hits: list[float] = []
    for i, r in enumerate(test_rows):
        q = vec(r["anchor_tokens"])
        scores = [cos(q, c) for c in cands]
        hits.append(1.0 if int(np.argmax(scores)) == i else 0.0)
    return hits


def eval_encoder_r1(model: nn.Module, vocab: TokenVocab, test_rows: list[dict[str, Any]], device: torch.device) -> tuple[list[float], float, float]:
    model.eval()
    with torch.no_grad():
        za = model(vocab.encode([r["anchor_tokens"] for r in test_rows]).to(device)).float().cpu()
        zg = model(vocab.encode([r["good_view_tokens"] for r in test_rows]).to(device)).float().cpu()
        zn = model(vocab.encode([r["sibling_neg_tokens"] for r in test_rows]).to(device)).float().cpu()
    cands = torch.cat([zg, zn], dim=0)
    sims = za @ cands.T
    hits = [1.0 if int(sims[i].argmax().item()) == i else 0.0 for i in range(len(test_rows))]
    norm_rankme, dead_pct = rankme_and_dead_dims(torch.cat([za, zg], dim=0).numpy())
    return hits, norm_rankme, dead_pct


def bootstrap_delta_ci95(a: list[float], b: list[float], seed: int = 20261228, n_boot: int = 1000) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    da, db = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, len(da), size=len(da))
        diffs[i] = float(da[idx].mean() - db[idx].mean())
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"delta": round(float(da.mean() - db.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def train_arm(arm: str, seed: int, vocab: TokenVocab, train_rows: list[dict[str, Any]], device: torch.device,
              steps: int, batch_size: int, min_free_vram_mib: int) -> tuple[StructuredTokenEncoder, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = StructuredTokenEncoder(len(vocab.id_of)).to(device)
    amp = device.type == "cuda"
    if arm == "C":
        return model, {"steps": 0, "final_loss": None, "min_free_vram_mib": None}
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    min_free: int | None = None
    last_loss = 0.0
    model.train()
    for step in range(1, steps + 1):
        batch = [train_rows[rng.randrange(len(train_rows))] for _ in range(batch_size)]
        xa = vocab.encode([r["anchor_tokens"] for r in batch]).to(device)
        xg = vocab.encode([r["good_view_tokens"] for r in batch]).to(device)
        xn = vocab.encode([r["sibling_neg_tokens"] for r in batch]).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            za, zg, zn = model(xa), model(xg), model(xn)
            if arm == "A":
                cands = torch.cat([zg, zn], dim=0)
                logits = (za.float() @ cands.float().T) / 0.1
                loss = F.cross_entropy(logits, torch.arange(len(batch), device=device))
            else:  # Arm J: prediction MSE + SIGReg (no sibling contrastive loss)
                loss = F.mse_loss(za.float(), zg.float()) + 0.1 * sigreg_cov_loss(torch.cat([za.float(), zg.float()], dim=0))
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        last_loss = float(loss.detach().cpu().item())
        if amp and step % 10 == 0:
            free_b, _ = torch.cuda.mem_get_info(device)
            free_mib = int(free_b // (1024 * 1024))
            min_free = free_mib if min_free is None else min(min_free, free_mib)
            if free_mib < min_free_vram_mib:
                raise RuntimeError(f"VRAM floor violated: free={free_mib} MiB < {min_free_vram_mib} MiB")
    return model, {"steps": steps, "final_loss": round(last_loss, 5), "min_free_vram_mib": min_free}


def _acquire_lease(lease_path: Path | None, holder: str) -> Any:
    if lease_path is None:
        return None
    spec = importlib.util.spec_from_file_location("rtx_lease", lease_path)
    if not spec or not spec.loader:
        raise RuntimeError(f"Invalid lease helper: {lease_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not mod.wait_and_acquire(holder, "JEPA-X3 X3R-3 training", 1800, timeout_s=30, pid=os.getpid()):
        raise RuntimeError("GPU lease not acquired")
    return mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="JEPA-X3 X3R-3 FP16 structured-token trainer")
    ap.add_argument("--data-jsonl", type=Path, required=True, help="JSONL with train/test structured-token triples")
    ap.add_argument("--receipt", type=Path, required=True, help="Output sealed JSON receipt path")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 (RTX 2070/T4 FP16) or cpu (smoke only)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--min-free-vram-mib", type=int, default=1536, help="1536 on RTX 2070; 4300 on Tesla T4")
    ap.add_argument("--lease", type=Path, default=None, help="Optional GPU lease helper (e.g. deploy/rtx2070/rtx2070_gpu_lease.py)")
    a = ap.parse_args(argv)
    if a.receipt.exists():
        raise SystemExit(f"Refusing to overwrite existing receipt: {a.receipt}")

    rows = [json.loads(line) for line in a.data_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows = [r for r in rows if r.get("split") == "train"]
    test_rows = [r for r in rows if r.get("split") == "test"]
    if not train_rows or not test_rows:
        raise SystemExit("Dataset must contain non-empty 'train' and 'test' splits")

    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False (fail closed)")

    vocab = TokenVocab(train_rows)
    seeds = [int(s.strip()) for s in a.seeds.split(",") if s.strip()]
    b5_hits = b5_surface_r1(test_rows)
    holder = f"hivemind-x3r3-{os.getpid()}"
    lease_mod = _acquire_lease(a.lease, holder) if device.type == "cuda" else None
    try:
        per_arm: dict[str, dict[str, Any]] = {}
        hits_by_arm: dict[str, list[float]] = {}
        for arm in ("A", "J", "C"):
            seed_reports, pooled_hits = [], []
            for seed in seeds:
                model, tr = train_arm(arm, seed, vocab, train_rows, device, a.steps, a.batch_size, a.min_free_vram_mib)
                hits, norm_rm, dead_pct = eval_encoder_r1(model, vocab, test_rows, device)
                pooled_hits.extend(hits)
                seed_reports.append({"seed": seed, "r1": round(float(np.mean(hits)), 4),
                                     "norm_rankme": norm_rm, "dead_dims_pct": dead_pct, **tr})
            hits_by_arm[arm] = pooled_hits
            per_arm[arm] = {"mean_r1": round(float(np.mean(pooled_hits)), 4), "per_seed": seed_reports}
        gpu_info: dict[str, Any] = {"device": str(device), "fp16_amp": device.type == "cuda", "bf16_used": False}
        if device.type == "cuda":
            gpu_info["name"] = torch.cuda.get_device_name(device)
            gpu_info["peak_cuda_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
    finally:
        if lease_mod is not None:
            lease_mod.release(holder)

    b5_pooled = b5_hits * len(seeds)
    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "recorded_utc": datetime.now(UTC).isoformat(),
        "evidence": device.type == "cuda",
        "no_tier_self_promoted": True,
        "data_sha256": hashlib.sha256(a.data_jsonl.read_bytes()).hexdigest(),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "vocab_size": len(vocab.id_of),
        "seeds": seeds,
        "gpu": gpu_info,
        "b5_surface_r1": round(float(np.mean(b5_hits)), 4),
        "arms": per_arm,
        "delta_A_vs_B5": bootstrap_delta_ci95(hits_by_arm["A"], b5_pooled),
        "delta_A_vs_J": bootstrap_delta_ci95(hits_by_arm["A"], hits_by_arm["J"]),
    }
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"evidence": receipt["evidence"], "b5": receipt["b5_surface_r1"],
                      "arm_A": per_arm["A"]["mean_r1"], "arm_J": per_arm["J"]["mean_r1"],
                      "receipt_sha256": receipt["receipt_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
