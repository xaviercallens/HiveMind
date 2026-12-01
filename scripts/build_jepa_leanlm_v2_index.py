#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Build the pre-computed JEPA-LeanLM v2 (`Run6F` Qwen2.5-Coder-1.5B InfoNCE+P0) 1536-dim latent index bank on Disk 2.

Uses the local CPU-only loopback `llama-server --embedding --pooling mean -ngl 0` daemon
(`http://127.0.0.1:8096/v1/embeddings`, 0 MiB GPU VRAM) running `jepa-leanlm-v2-qwen25-1.5b-infonce-q8_0.gguf`
so that the cached theorem bank and live query embeddings share the exact same 1536-dim mean-pooled
latent space with zero GPU contention and <1s cold start for `http://127.0.0.1:8094/v2/jepa/*`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.jepa_leanlm_integration import validate_loopback_http_url  # noqa: E402
from hivemind.jepa.jepa_leanlm_server import (  # noqa: E402
    DEFAULT_V2_EMBED_URL,
    IndexedLean4Theorem,
    harvest_user_and_frontier_lean4_index,
)
from hivemind.jepa.latent_jepa_wsp_critic import (  # noqa: E402
    compute_payload_sha256,
    fit_frozen_jepa_predictor_closed_form,
)
from hivemind.jepa.lean4_corpus_jepa_pipeline import DEFAULT_DISK2_OUTPUT_DIR  # noqa: E402
from hivemind.jepa.nullspace_jepa_rescuer import (  # noqa: E402
    NullspaceJepaRescueConfig,
    measure_rankme_and_cosine_isotropy,
)

DEFAULT_V2_EMBED_MODEL: str = "jepa-leanlm-v2-infonce:latest"
DEFAULT_V2_BANK_PATH: Path = DEFAULT_DISK2_OUTPUT_DIR / "v2_release" / "jepa_leanlm_v2_index_bank.pt"


def embed_v2_http_batch(
    texts: Sequence[str],
    *,
    embed_url: str = DEFAULT_V2_EMBED_URL,
    model: str = DEFAULT_V2_EMBED_MODEL,
    max_chars: int = 900,
    timeout_s: float = 120.0,
) -> torch.Tensor:
    """Embed a batch of strings via local loopback OpenAI `/v1/embeddings` (`llama-server --pooling mean -ngl 0`)."""
    safe_url = validate_loopback_http_url(embed_url, label="embed_url")
    cleaned = [t[:max_chars] if t and t.strip() else "theorem empty : True" for t in texts]
    payload = json.dumps(
        {
            "model": model,
            "input": cleaned,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{safe_url}/v1/embeddings",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    rows = data.get("data")
    if not isinstance(rows, list) or len(rows) != len(cleaned):
        raise RuntimeError(
            f"Unexpected /v1/embeddings response: keys={list(data.keys())}, len={len(rows) if isinstance(rows, list) else None}"
        )
    rows_sorted = sorted(rows, key=lambda r: int(r.get("index", 0)))
    embs = [r["embedding"] for r in rows_sorted]
    mat = torch.tensor(embs, dtype=torch.float32)
    return F.normalize(mat, p=2.0, dim=-1)


def build_v2_index_bank(
    theorems: Sequence[IndexedLean4Theorem],
    *,
    embed_url: str = DEFAULT_V2_EMBED_URL,
    embed_model: str = DEFAULT_V2_EMBED_MODEL,
    batch_size: int = 16,
    max_chars: int = 900,
    out_path: Path = DEFAULT_V2_BANK_PATH,
) -> dict[str, Any]:
    """Encode all indexed Lean 4 theorems with `jepa-leanlm-v2-infonce` (`:8096`) and fit the Ridge target predictor."""
    t0 = time.perf_counter()
    n = len(theorems)
    if n < 2:
        raise ValueError(f"Need at least 2 indexed theorems, got {n}")

    ctx_chunks: list[torch.Tensor] = []
    tgt_chunks: list[torch.Tensor] = []
    for start in range(0, n, batch_size):
        sub = theorems[start : start + batch_size]
        z_a = embed_v2_http_batch(
            [t.theorem_signature for t in sub],
            embed_url=embed_url,
            model=embed_model,
            max_chars=max_chars,
        )
        z_b = embed_v2_http_batch(
            [t.proof_term for t in sub],
            embed_url=embed_url,
            model=embed_model,
            max_chars=max_chars,
        )
        ctx_chunks.append(z_a)
        tgt_chunks.append(z_b)
        done = min(n, start + batch_size)
        if done % 160 == 0 or done == n:
            print(f"  [JEPA v2 Index] embedded {done}/{n} theorems ({time.perf_counter() - t0:.1f}s)", flush=True)

    z_ctx = F.normalize(torch.cat(ctx_chunks, dim=0), p=2.0, dim=-1)
    z_tgt = F.normalize(torch.cat(tgt_chunks, dim=0), p=2.0, dim=-1)
    d_model = int(z_ctx.shape[1])

    # Fit closed-form Ridge predictor on deterministic 85% train slice; calibrate trap energy on 15% held-out slice
    idx_all = list(range(n))
    rng = random.Random(20261201)
    rng.shuffle(idx_all)
    split = max(2, int(n * 0.85))
    tr_idx = idx_all[:split]
    va_idx = idx_all[split:] if split < n else idx_all[: max(2, n // 5)]

    pred_fit = fit_frozen_jepa_predictor_closed_form(
        z_ctx[tr_idx].to(torch.float64),
        z_tgt[tr_idx].to(torch.float64),
        mode="linear",
        ridge_lambda=1e-2,
        seed=20261201,
    )
    w_pred = pred_fit.w1.to(torch.float32)
    b_pred = pred_fit.b1.to(torch.float32)

    # Measure held-out valid vs swapped-proof trap separation and calibrate threshold
    with torch.no_grad():
        zv_ctx = z_ctx[va_idx]
        zv_tgt = z_tgt[va_idx]
        pred_v = F.normalize(zv_ctx @ w_pred.T + b_pred.unsqueeze(0), p=2.0, dim=-1)
        e_valid = ((pred_v - zv_tgt) ** 2).sum(dim=-1).numpy()
        # Shift by 1 (derangement) for authentic swapped-proof traps
        zv_swap = torch.roll(zv_tgt, shifts=1, dims=0)
        e_swap = ((pred_v - zv_swap) ** 2).sum(dim=-1).numpy()
        # Threshold maximizing balanced accuracy on held-out slice
        cands = np.unique(np.concatenate([e_valid, e_swap]))
        best_th = float(np.median(cands))
        best_acc = -1.0
        for th in cands[:: max(1, len(cands) // 200)]:
            acc = 0.5 * (float((e_valid < th).mean()) + float((e_swap >= th).mean()))
            if acc > best_acc:
                best_acc, best_th = acc, float(th)
        # AUROC on held-out authentic swapped proofs
        auroc = float(np.mean(e_swap[:, None] > e_valid[None, :]) + 0.5 * np.mean(e_swap[:, None] == e_valid[None, :]))
        # Pure-latent Recall@5 on held-out slice
        sim_mat = (pred_v @ zv_tgt.T).numpy()
        ranks = [int(np.where(np.argsort(-sim_mat[i]) == i)[0][0]) + 1 for i in range(len(va_idx))]
        r1 = sum(1 for r in ranks if r <= 1) / float(len(ranks))
        r5 = sum(1 for r in ranks if r <= 5) / float(len(ranks))

    iso = measure_rankme_and_cosine_isotropy(
        z_ctx[: min(256, n)].to(torch.float64),
        config=NullspaceJepaRescueConfig(min_normalized_rankme=0.05, min_one_minus_cos=0.05),
    )

    meta: dict[str, Any] = {
        "schema": "hivemind.jepa.jepa_leanlm_v2_index_bank/1",
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "embed_url": embed_url,
        "embed_model": embed_model,
        "pooling": "mean",
        "max_chars": int(max_chars),
        "d_model": d_model,
        "total_theorems": n,
        "rankme": round(float(iso.rankme), 4),
        "normalized_rankme": round(float(iso.normalized_rankme), 4),
        "mean_pairwise_cosine": round(float(iso.mean_pairwise_cosine), 4),
        "one_minus_cosine": round(float(iso.one_minus_cosine), 4),
        "isotropy_passed": bool(iso.passed),
        "val_swapped_trap_auroc": round(auroc, 4),
        "val_swapped_trap_acc": round(best_acc, 4),
        "trap_energy_threshold": round(best_th, 5),
        "valid_energy_mean": round(float(e_valid.mean()), 5),
        "swap_energy_mean": round(float(e_swap.mean()), 5),
        "val_pure_latent_r1": round(r1, 4),
        "val_pure_latent_r5": round(r5, 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    meta["meta_sha256"] = compute_payload_sha256(meta)

    payload = {
        "meta": meta,
        "item_ids": [t.item_id for t in theorems],
        "z_ctx_bank": z_ctx.cpu(),
        "z_tgt_bank": z_tgt.cpu(),
        "w_pred": w_pred.cpu(),
        "b_pred": b_pred.cpu(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    meta_json_path = out_path.with_suffix(".json")
    meta_json_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, sort_keys=True), flush=True)
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embed-url", default=DEFAULT_V2_EMBED_URL)
    parser.add_argument("--embed-model", default=DEFAULT_V2_EMBED_MODEL)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-chars", type=int, default=900)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_V2_BANK_PATH)
    args = parser.parse_args(argv)

    theorems = harvest_user_and_frontier_lean4_index()
    print(f"Harvested {len(theorems)} zero-sorry Lean 4 theorems for JEPA-LeanLM v2 index.", flush=True)
    build_v2_index_bank(
        theorems,
        embed_url=args.embed_url,
        embed_model=args.embed_model,
        batch_size=args.batch_size,
        max_chars=args.max_chars,
        out_path=args.out_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
