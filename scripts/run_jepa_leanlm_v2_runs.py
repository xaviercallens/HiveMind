#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Execute JEPA-LeanLM Run 2 (Lean 4 Scientific Paper Improvements) & Run 3 (Multi-Dataset Python/Sci Expansion) on Tesla T4."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.jepa_leanlm_v2_optimizer import (  # noqa: E402
    DEFAULT_DISK2_OUTPUT_DIR,
    JepaLeanLMV2RunConfig,
    run_jepa_leanlm_v2_improvement_experiment,
)


def main() -> int:
    out_dir = DEFAULT_DISK2_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== [Run 2] Executing Improved JEPA-LeanLM v2 on 10-Domain Lean 4 Corpus (Tesla T4) ===", flush=True)
    cfg_run2 = JepaLeanLMV2RunConfig(
        steps=60,
        batch_size=16,
        lr=3e-3,
        jepa_lam=0.18,
        vicreg_lam=0.025,
        trap_lam=0.06,
        tactic_skeleton_lam=0.035,
        ema_tau=0.985,
        prefer_cuda=True,
        include_python_scientific_repos=False,
        output_dir=out_dir,
    )
    receipt_run2 = run_jepa_leanlm_v2_improvement_experiment(
        cfg_run2,
        receipt_path=out_dir / "JEPA_LEANLM_RUN2_LEAN4_RECEIPT.json",
    )
    print(
        json.dumps(
            {
                "run": "Run2_Lean4_10_Domains",
                "total_corpus_pairs": receipt_run2["total_corpus_pairs"],
                "elapsed_seconds": receipt_run2["elapsed_seconds"],
                "peak_vram_mib": receipt_run2["peak_vram_mib"],
                "free_vram_after_mib": receipt_run2["free_vram_after_mib"],
                "v2_vs_v1_deltas": receipt_run2["v2_vs_v1_deltas"],
                "run2_retrieval": receipt_run2["arms"]["Run2_J_v2_lecun_improved"]["retrieval_metrics"],
                "run2_trap_separation": receipt_run2["arms"]["Run2_J_v2_lecun_improved"]["epistemic_trap_separation"],
                "receipt_sha256": receipt_run2["receipt_sha256"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )

    print("\n=== [Run 3] Executing Multi-Dataset JEPA-LeanLM v2 (Lean 4 + Internal Python/Sci Repos) ===", flush=True)
    cfg_run3 = JepaLeanLMV2RunConfig(
        steps=60,
        batch_size=16,
        lr=3e-3,
        jepa_lam=0.18,
        vicreg_lam=0.025,
        trap_lam=0.06,
        tactic_skeleton_lam=0.035,
        ema_tau=0.985,
        prefer_cuda=True,
        include_python_scientific_repos=True,
        output_dir=out_dir,
    )
    receipt_run3 = run_jepa_leanlm_v2_improvement_experiment(
        cfg_run3,
        receipt_path=out_dir / "JEPA_LEANLM_RUN3_MULTIDATASET_RECEIPT.json",
    )
    print(
        json.dumps(
            {
                "run": "Run3_MultiDataset_Lean4_Plus_Python_Sci",
                "total_corpus_pairs": receipt_run3["total_corpus_pairs"],
                "counts_by_source": receipt_run3["counts_by_source"],
                "elapsed_seconds": receipt_run3["elapsed_seconds"],
                "peak_vram_mib": receipt_run3["peak_vram_mib"],
                "free_vram_after_mib": receipt_run3["free_vram_after_mib"],
                "v2_vs_v1_deltas": receipt_run3["v2_vs_v1_deltas"],
                "run3_retrieval": receipt_run3["arms"]["Run2_J_v2_lecun_improved"]["retrieval_metrics"],
                "run3_trap_separation": receipt_run3["arms"]["Run2_J_v2_lecun_improved"]["epistemic_trap_separation"],
                "receipt_sha256": receipt_run3["receipt_sha256"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
