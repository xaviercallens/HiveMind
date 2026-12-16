#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Torch-free CPU benchmark for LiteJepaLeanLMEngine int8 E8 theorem bank & certified Top-K retrieval."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from hivemind.jepa.jepa_leanlm_lite import LiteJepaLeanLMEngine

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECEIPT_PATH = (
    REPO_ROOT / "artifacts" / "experiments" / "E_JEPA_LEANLM_LITE_E8_TOPK_RECEIPT_2026-12-15.json"
)

QUERIES: tuple[str, ...] = (
    "Prove theorem ef21_telescoping error feedback conservation in Lean 4",
    "Verify multi_krum byzantine resilience and quorum consensus in HiveMindSpec",
    "Prove PoS slashing stake bound and HIVE ledger balance conservation",
    "Check nullspace orthogonal projection P0 annihilation theorem without sorry",
    "Prove sigreg variance bound and rankme non-collapse inequality",
    "Verify Diloco outer momentum convergence step and clipping bound",
    "Prove lattice quantization covering radius and parity preservation",
    "Check AMCP message signature verification and replay protection",
    "Prove credit allocation fairness and guild treasury invariant",
    "Verify swarm routing latency SLA and VRAM headroom guard",
)


def run_benchmark() -> dict[str, Any]:
    torch_loaded_at_start = "torch" in sys.modules
    engine = LiteJepaLeanLMEngine(latent_dim=128)
    bank_stats = engine.build_e8_compressed_index(scale=0.04)

    exact_topk_matches = 0
    total_eligible = 0
    total_pruned = 0
    per_query: list[dict[str, Any]] = []

    for q in QUERIES:
        ref = engine.retrieve(q, top_k=5)
        e8 = engine.retrieve_e8_certified(q, top_k=5, scale=0.04)
        ref_ids = [h["item_id"] for h in ref["hits"]]
        e8_ids = [h["item_id"] for h in e8["hits"]]
        exact_match = ref_ids == e8_ids
        if exact_match:
            exact_topk_matches += 1
        cert = e8["e8_certification"]
        total_eligible += int(cert["eligible_theorems"])
        total_pruned += int(cert["pruned_theorems"])
        per_query.append(
            {
                "query": q,
                "exact_topk5_match": exact_match,
                "pruned_theorems": cert["pruned_theorems"],
                "eligible_theorems": cert["eligible_theorems"],
                "pruned_fraction": cert["pruned_fraction"],
                "reranked_boundary_count": cert["reranked_boundary_count"],
            }
        )

    torch_loaded_at_end = "torch" in sys.modules
    payload: dict[str, Any] = {
        "schema": "hivemind.jepa_leanlm_lite_e8_topk_receipt.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch_free_verified": (not torch_loaded_at_start) and (not torch_loaded_at_end),
        "e8_bank_stats": bank_stats,
        "summary": {
            "n_queries": len(QUERIES),
            "exact_topk5_matches": exact_topk_matches,
            "exact_topk5_parity_pct": round(100.0 * exact_topk_matches / len(QUERIES), 2),
            "total_eligible_theorems": total_eligible,
            "total_pruned_theorems": total_pruned,
            "mean_pruned_fraction": round(total_pruned / max(total_eligible, 1), 4),
            "ram_compression_ratio_vs_float64": bank_stats["ram_compression_ratio_vs_float64"],
        },
        "per_query": per_query,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark torch-free E8 certified Top-K retrieval in jepa_leanlm_lite.")
    parser.add_argument("--output", type=Path, default=DEFAULT_RECEIPT_PATH)
    args = parser.parse_args()

    receipt = run_benchmark()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote sealed receipt to {args.output} (sha256={receipt['receipt_sha256'][:16]}...)")
    print(json.dumps(receipt["e8_bank_stats"], indent=2))
    print(json.dumps(receipt["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
