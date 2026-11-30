#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CLI Runner for the Comprehensive Held-Out Inference Benchmark of JEPA-LeanMM (`HiveLean-2026`) on Tesla T4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.lean4_corpus_jepa_pipeline import (  # noqa: E402
    DEFAULT_DISK2_DATALAKE_ROOT,
    DEFAULT_DISK2_LEAN_SOURCES_ROOT,
    DEFAULT_DISK2_OUTPUT_DIR,
    Lean4CorpusSpec,
)
from hivemind.jepa.lean4_jepa_inference_benchmark import (  # noqa: E402
    run_lean4_jepa_comprehensive_inference_benchmark,
    verify_lean4_jepa_inference_benchmark_receipt,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DISK2_OUTPUT_DIR)
    parser.add_argument("--train-steps", type=int, default=40)
    parser.add_argument("--per-domain-holdout-cap", type=int, default=32)
    parser.add_argument(
        "--receipt-out",
        type=Path,
        default=ROOT / "artifacts" / "experiments" / "LEAN4_JEPA_LLM_INFERENCE_BENCHMARK_T4_2026-11-30.json",
    )
    args = parser.parse_args(argv)

    spec = Lean4CorpusSpec(
        lean_sources_root=DEFAULT_DISK2_LEAN_SOURCES_ROOT,
        datalake_root=DEFAULT_DISK2_DATALAKE_ROOT,
        output_dir=args.output_dir,
        max_flt_pairs=800,
        max_navierstokes_pairs=400,
        max_euler_pairs=400,
        max_openai_math_pairs=600,
        max_alpoge_rh_pairs=600,
        max_openai_ten_proofs_pairs=400,
        max_pnt_robin_pairs=400,
        max_physlib_pairs=300,
        max_tnlean_pairs=300,
        max_atlas_pairs=300,
        max_slt_quantum_pairs=150,
    )
    receipt = run_lean4_jepa_comprehensive_inference_benchmark(
        corpus_spec=spec,
        train_steps=args.train_steps,
        per_domain_holdout_cap=args.per_domain_holdout_cap,
        prefer_cuda=True,
        receipt_path=args.receipt_out,
    )
    verified = verify_lean4_jepa_inference_benchmark_receipt(receipt)
    print(
        json.dumps(
            {
                "verified": verified,
                "device": receipt["device"],
                "gpu_name": receipt["gpu_name"],
                "peak_vram_mib": receipt["peak_vram_mib"],
                "free_vram_after_mib": receipt["free_vram_after_mib"],
                "latency_summary": receipt["latency_summary"],
                "triaxial_epistemic_falsification": receipt["triaxial_epistemic_falsification"],
                "arms_macro_summary": {
                    arm: {
                        k: v
                        for k, v in data.items()
                        if k != "per_domain_holdout"
                    }
                    for arm, data in receipt["arms_inference"].items()
                },
                "j_stp_per_domain_holdout": receipt["arms_inference"]["J_stp"]["per_domain_holdout"],
                "j_pairs_per_domain_holdout": receipt["arms_inference"]["J_pairs"]["per_domain_holdout"],
                "receipt_sha256": receipt["receipt_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
