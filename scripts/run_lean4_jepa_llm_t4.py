#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CLI Runner for the Lean 4 JEPA-LLM (Anthropic FLT + OpenAI Navier-Stokes/Euler) on Tesla T4."""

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
    run_lean4_jepa_t4_experiment,
    verify_lean4_jepa_t4_receipt,
)
from hivemind.jepa.lean4_kernel_cache_optimizer import configure_disk2_cache_offload  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean-sources-root", type=Path, default=DEFAULT_DISK2_LEAN_SOURCES_ROOT)
    parser.add_argument("--datalake-root", type=Path, default=DEFAULT_DISK2_DATALAKE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DISK2_OUTPUT_DIR)
    parser.add_argument("--max-flt-pairs", type=int, default=400)
    parser.add_argument("--max-ns-pairs", type=int, default=200)
    parser.add_argument("--max-euler-pairs", type=int, default=200)
    parser.add_argument("--max-openai-math-pairs", type=int, default=0)
    parser.add_argument("--max-physlib-pairs", type=int, default=0)
    parser.add_argument("--max-tnlean-pairs", type=int, default=0)
    parser.add_argument("--max-atlas-pairs", type=int, default=0)
    parser.add_argument("--max-slt-quantum-pairs", type=int, default=0)
    parser.add_argument("--max-alpoge-rh-pairs", type=int, default=0)
    parser.add_argument("--max-openai-ten-proofs-pairs", type=int, default=0)
    parser.add_argument("--max-pnt-robin-pairs", type=int, default=0)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--jepa-lam", type=float, default=0.15)
    parser.add_argument("--stp-lam", type=float, default=0.05)
    parser.add_argument(
        "--receipt-out",
        type=Path,
        default=ROOT / "artifacts" / "experiments" / "LEAN4_JEPA_LLM_FLT_NS_T4_2026-11-29.json",
    )
    args = parser.parse_args(argv)

    configure_disk2_cache_offload(args.output_dir / "cache_offload", apply_to_os_environ=True)

    spec = Lean4CorpusSpec(
        lean_sources_root=args.lean_sources_root,
        datalake_root=args.datalake_root,
        output_dir=args.output_dir,
        max_flt_pairs=args.max_flt_pairs,
        max_navierstokes_pairs=args.max_ns_pairs,
        max_euler_pairs=args.max_euler_pairs,
        max_openai_math_pairs=args.max_openai_math_pairs,
        max_physlib_pairs=args.max_physlib_pairs,
        max_tnlean_pairs=args.max_tnlean_pairs,
        max_atlas_pairs=args.max_atlas_pairs,
        max_slt_quantum_pairs=args.max_slt_quantum_pairs,
        max_alpoge_rh_pairs=args.max_alpoge_rh_pairs,
        max_openai_ten_proofs_pairs=args.max_openai_ten_proofs_pairs,
        max_pnt_robin_pairs=args.max_pnt_robin_pairs,
    )
    receipt = run_lean4_jepa_t4_experiment(
        corpus_spec=spec,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        jepa_lam=args.jepa_lam,
        stp_lam=args.stp_lam,
        prefer_cuda=True,
        receipt_path=args.receipt_out,
    )
    verified = verify_lean4_jepa_t4_receipt(receipt)
    summary = {
        "verified": verified,
        "device": receipt["device"],
        "gpu_name": receipt["gpu_name"],
        "peak_vram_mib": receipt["peak_vram_mib"],
        "free_vram_after_mib": receipt["free_vram_after_mib"],
        "t4_vram_floor_4300_mib_ok": receipt["t4_vram_floor_4300_mib_ok"],
        "total_records": receipt["corpus_manifest"]["total_records"],
        "counts_by_source": receipt["corpus_manifest"]["counts_by_source"],
        "is_disjoint": receipt["corpus_manifest"]["is_disjoint"],
        "arms_summary": receipt["arms_summary"],
        "nullspace_rescue": receipt["nullspace_rescue"],
        "jepa_wsp_accepted": receipt["jepa_wsp_operculation_receipt"]["accepted"],
        "bee_foraging_domain_weights": receipt["jepa_wsp_operculation_receipt"]["bee_foraging_domain_weights"],
        "receipt_sha256": receipt["receipt_sha256"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
