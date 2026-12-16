#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Reproducible CPU benchmark sealing E8-certified Semantic Alveole Routing & JEPA-WSP Critic intervals."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from hivemind.jepa.latent_jepa_wsp_critic import (
    evaluate_jepa_surprise_e8_certified,
    fit_frozen_jepa_predictor_closed_form,
)
from hivemind.jepa.semantic_alveole_router import (
    DEFAULT_ALVEOLE_DOMAINS,
    SemanticAlveoleRouterConfig,
    fit_paired_view_jepa_router_from_prompts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECEIPT_PATH = (
    REPO_ROOT / "artifacts" / "experiments" / "E_E8_ROUTER_AND_WSP_CRITIC_RECEIPT_2026-12-15.json"
)

TRAIN_PROMPTS: tuple[tuple[str, str], ...] = (
    ("Write a FastAPI Python endpoint with pytest unit tests and pydantic validation", "code_python"),
    ("Debug numpy pytorch asyncio pandas dataframe pipeline in Python", "code_python"),
    ("Compute matrix eigenvalue spectrum determinant and Fourier Laplacian integral", "math_reasoning"),
    ("Prove Sobolev inequality polynomial root bound and calculus theorem", "math_reasoning"),
    ("Simulate symplectic Navier-Stokes Hamiltonian Kepler exoplanet dynamics", "physics_sim"),
    ("Model Kerr black hole superfluid Reynolds Lagrangian conservation", "physics_sim"),
    ("Implement zero-copy Rust cargo crate with tokio borrow checker lifetimes", "systems_rust"),
    ("Optimize unsafe rustc SIMD rayon serde crate in Rust", "systems_rust"),
    ("Audit SQL injection XSS SSRF CVE exploit payload with Ed25519 TLS", "cyber_sec"),
    ("Scan firewall egress rules trojan unicode malware vulnerability", "cyber_sec"),
    ("Analyze CRISPR Cas9 genome protein folding mRNA clinical pharmacology", "bio_med"),
    ("Evaluate antibody DNA RNA sequence alignment and metabolic pathway", "bio_med"),
    ("Prove Lean 4 theorem with omega nlinarith tactic Mathlib zero sorry", "formal_lean4"),
    ("Close Lean4 lemma obligation and verify propext Quot.sound axioms", "formal_lean4"),
    ("Hello how are you doing today what is the weather this weekend", "general_chat"),
    ("Bonjour peux-tu partager une recette simple et quelques conseils voyage", "general_chat"),
)

EVAL_PROMPTS: tuple[str, ...] = (
    "Write a FastAPI pytest endpoint in Python with pydantic",
    "Compute Fourier Laplacian eigenvalue spectrum and matrix determinant",
    "Simulate Hamiltonian Kepler symplectic exoplanet dynamics",
    "Fix Rust cargo tokio borrow checker lifetimes in crate",
    "Audit CVE SQL injection XSS SSRF vulnerability with TLS",
    "Analyze CRISPR Cas9 protein folding and RNA sequence alignment",
    "Prove Lean 4 Mathlib theorem with omega tactic without sorry",
    "Hello what is the weather like for a casual weekend walk",
    "zxqvbnm plkjhgf 9876543210 completely out of distribution gibberish",
    "   ",
)


def run_benchmark() -> dict[str, Any]:
    # 1. Semantic Alveole Router E8-Certified Zero-Misroute Benchmark
    cfg = SemanticAlveoleRouterConfig(feature_dim=256, temperature=0.20, min_cosine_similarity=0.18)
    router = fit_paired_view_jepa_router_from_prompts(
        [p for p, _ in TRAIN_PROMPTS],
        [d for _, d in TRAIN_PROMPTS],
        alveole_names=DEFAULT_ALVEOLE_DOMAINS,
        config=cfg,
    )
    lip_router = router.certify_router_lipschitz()

    misroutes = 0
    fallback_mismatches = 0
    certified_direct = 0
    ratios: list[float] = []
    for prompt in EVAL_PROMPTS:
        ref = router.route_prompt(prompt)
        e8 = router.route_prompt_e8_certified(prompt, scale=0.0008)
        rec = e8["receipt"]
        if rec.selected_alveole != ref.selected_alveole:
            misroutes += 1
        if rec.fallback_triggered != ref.fallback_triggered:
            fallback_mismatches += 1
        if e8["certified_from_e8"]:
            certified_direct += 1
        ratios.append(float(e8["compression_ratio_vs_fp32"]))

    # 2. Frozen Latent JEPA-WSP Critic Certified E8 Surprise Intervals (linear & MLP modes)
    gen = torch.Generator(device="cpu").manual_seed(20261215)
    z_ctx_train = torch.randn(96, 64, generator=gen, dtype=torch.float64) * 0.35
    true_w = torch.randn(64, 64, generator=gen, dtype=torch.float64) * 0.12
    z_tgt_train = z_ctx_train @ true_w.T + torch.randn(96, 64, generator=gen, dtype=torch.float64) * 0.04

    z_ctx_eval = torch.randn(40, 64, generator=gen, dtype=torch.float64) * 0.35
    z_tgt_good = z_ctx_eval @ true_w.T + torch.randn(40, 64, generator=gen, dtype=torch.float64) * 0.03
    z_tgt_bad = z_ctx_eval @ true_w.T + torch.randn(40, 64, generator=gen, dtype=torch.float64) * 0.35

    wsp_results: dict[str, Any] = {}
    for mode in ("linear", "mlp"):
        pred = fit_frozen_jepa_predictor_closed_form(
            z_ctx_train, z_tgt_train, mode=mode, activation="tanh", residual=False, ridge_lambda=1e-1, seed=42
        )
        ev_good = evaluate_jepa_surprise_e8_certified(pred, z_ctx_eval, z_tgt_good, scale=0.025)
        ev_bad = evaluate_jepa_surprise_e8_certified(pred, z_ctx_eval, z_tgt_bad, scale=0.025)
        # Certified operculation separation: good candidate's upper bound strictly below bad candidate's lower bound!
        strictly_separated = ev_good["e_jepa_interval_hi"] < ev_bad["e_jepa_interval_lo"]
        wsp_results[mode] = {
            "predictor_lipschitz_upper": round(ev_good["predictor_lipschitz_upper"], 6),
            "compression_ratio_vs_fp32": round(ev_good["compression_ratio_vs_fp32"], 3),
            "good_interval": [round(ev_good["e_jepa_interval_lo"], 6), round(ev_good["e_jepa_interval_hi"], 6)],
            "good_exact": round(ev_good["e_jepa_exact"], 6),
            "good_enclosed": ev_good["certified_enclosure"],
            "bad_interval": [round(ev_bad["e_jepa_interval_lo"], 6), round(ev_bad["e_jepa_interval_hi"], 6)],
            "bad_exact": round(ev_bad["e_jepa_exact"], 6),
            "bad_enclosed": ev_bad["certified_enclosure"],
            "good_vs_bad_strictly_separated_from_e8": strictly_separated,
        }

    payload: dict[str, Any] = {
        "schema": "hivemind.e8_router_and_wsp_critic_receipt.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "semantic_alveole_router_e8": {
            "lipschitz_certificate": {k: round(v, 6) for k, v in lip_router.items()},
            "n_eval_prompts": len(EVAL_PROMPTS),
            "certified_direct_from_e8": certified_direct,
            "certified_direct_fraction": round(certified_direct / len(EVAL_PROMPTS), 4),
            "mean_compression_ratio_vs_fp32": round(sum(ratios) / len(ratios), 3),
            "selected_alveole_misroutes": misroutes,
            "fallback_trigger_mismatches": fallback_mismatches,
            "zero_misroutes_verified": (misroutes == 0 and fallback_mismatches == 0),
        },
        "latent_jepa_wsp_critic_e8": wsp_results,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark E8-certified Semantic Alveole Router and WSP Critic.")
    parser.add_argument("--output", type=Path, default=DEFAULT_RECEIPT_PATH)
    args = parser.parse_args()

    receipt = run_benchmark()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote sealed receipt to {args.output} (sha256={receipt['receipt_sha256'][:16]}...)")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
