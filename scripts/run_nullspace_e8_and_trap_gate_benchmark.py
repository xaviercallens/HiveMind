#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Reproducible CPU benchmark sealing isometric ker(V_0) E8 LoRA compression & zero-flip E8 Trap Gate."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hivemind.jepa.nullspace_e8_codec import (
    CertifiedE8EmbeddingTrapGate,
    _packet_sha256,
    build_nullspace_isometric_basis,
    compress_p0_lora_in_nullspace,
    decode_and_verify_p0_adapter_packet,
)
from hivemind.jepa.nullspace_jepa_rescuer import measure_rankme_and_cosine_isotropy

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECEIPT_PATH = (
    REPO_ROOT / "artifacts" / "experiments" / "E_NULLSPACE_E8_AND_TRAP_GATE_RECEIPT_2026-12-15.json"
)


def run_benchmark() -> dict[str, Any]:
    torch.manual_seed(20261215)
    rng = np.random.default_rng(20261215)

    # 1. Isometric ker(V_0) E8 LoRA Compression vs Naive Ambient E8 Quantization
    # Hidden dim d = 128, protected prose subspace rank r_0 = 32 -> ker(V_0) dim = 96 (exact 12 E8 blocks!)
    d_in, d_out, rank, r_prose = 128, 128, 16, 32
    v0 = torch.randn(r_prose, d_in, dtype=torch.float64)
    lora_b = torch.randn(d_out, rank, dtype=torch.float64) * 0.25
    lora_a = torch.randn(rank, d_in, dtype=torch.float64) * 0.35

    v0_ortho, u_perp = build_nullspace_isometric_basis(v0)
    pkt_e8, a_hat_e8, diag_e8 = compress_p0_lora_in_nullspace(
        lora_b, lora_a, v0, lora_scale=2.0, kind="E8", target_bits_per_dim=2.5
    )
    pkt_z, _, diag_z = compress_p0_lora_in_nullspace(
        lora_b, lora_a, v0, lora_scale=2.0, kind="Z", target_bits_per_dim=2.5
    )

    ok_dec, err_dec, a_dec = decode_and_verify_p0_adapter_packet(pkt_e8, u_perp, v0_ortho)
    assert ok_dec and err_dec is None and a_dec is not None

    # Negative controls: tampered SHA-256 & forged off-E8 codeword
    bad_cw = pkt_e8.codewords_a_null.copy()
    bad_cw[0, 0] += 0.25
    neg_sha_ok, neg_sha_reason, _ = decode_and_verify_p0_adapter_packet(
        replace(pkt_e8, codewords_a_null=bad_cw), u_perp, v0_ortho
    )
    forged_sha = _packet_sha256(
        pkt_e8.kind, pkt_e8.scale, pkt_e8.lora_b_shape, pkt_e8.lora_a_shape, pkt_e8.nullspace_dim, bad_cw
    )
    neg_lat_ok, neg_lat_reason, _ = decode_and_verify_p0_adapter_packet(
        replace(pkt_e8, codewords_a_null=bad_cw, payload_sha256=forged_sha), u_perp, v0_ortho
    )

    # Verify RankMe isotropy of activations after isometric E8 LoRA delta
    x_probe = torch.randn(64, d_in, dtype=torch.float64)
    y_exact = x_probe + (2.0 * (x_probe @ (lora_a @ u_perp @ u_perp.T).T) @ lora_b.T)
    y_e8 = x_probe + (2.0 * (x_probe @ a_hat_e8.T) @ lora_b.T)
    iso_exact = measure_rankme_and_cosine_isotropy(y_exact)
    iso_e8 = measure_rankme_and_cosine_isotropy(y_e8)

    # 2. Certified Zero-Flip E8-Compressed JEPA-X Embedding Trap Gate (256D = 32 exact E8 blocks)
    emb_dim = 256
    n_samples = 1000
    w_head = rng.standard_normal(emb_dim)
    w_head = w_head / np.linalg.norm(w_head)
    # Mix clear clean/trap embeddings + boundary-hugging hard examples
    z_embs = rng.normal(0.0, 0.35, size=(n_samples, emb_dim))
    labels = np.where(np.arange(n_samples) < n_samples // 2, 1.0, -1.0)
    shifts = rng.uniform(0.05, 1.6, size=n_samples) * labels
    z_embs = z_embs + shifts[:, None] * w_head[None, :]

    gate = CertifiedE8EmbeddingTrapGate(w_head, bias=0.0, threshold=0.0, scale=0.08)
    audit_per_vec = gate.audit_compressed_classification(z_embs, use_universal_covering_bound=False, eps_divisor=1.0)
    audit_univ = gate.audit_compressed_classification(z_embs, use_universal_covering_bound=True, eps_divisor=1.0)
    audit_neg = gate.audit_compressed_classification(z_embs, use_universal_covering_bound=False, eps_divisor=20.0)

    payload: dict[str, Any] = {
        "schema": "hivemind.nullspace_e8_and_trap_gate_receipt.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "isometric_nullspace_e8_lora": {
            "ambient_dim": d_in,
            "protected_prose_rank": r_prose,
            "nullspace_dim": int(diag_e8["nullspace_dim"]),
            "dimension_savings_pct": round(diag_e8["dimension_savings_pct"], 2),
            "e8_compression_ratio_vs_ambient_fp32": round(pkt_e8.compression_ratio_vs_ambient_fp32, 3),
            "e8_vs_z_fro_error_gain_pct": round(
                100.0 * (pkt_z.certified_a_fro_error_upper - pkt_e8.certified_a_fro_error_upper)
                / max(pkt_z.certified_a_fro_error_upper, 1e-12),
                2,
            ),
            "isometry_discrepancy": diag_e8["isometry_discrepancy"],
            "annihilation_norm_isometric_e8": diag_e8["annihilation_norm_isometric_e8"],
            "annihilation_norm_naive_ambient_e8": round(diag_e8["annihilation_norm_naive_ambient_e8"], 6),
            "zero_prose_leakage_verified": diag_e8["annihilation_norm_isometric_e8"] < 1e-12,
            "delta_w_actual_fro_error": round(diag_e8["delta_w_actual_fro_error"], 6),
            "delta_w_certified_fro_error_upper": round(diag_e8["delta_w_certified_fro_error_upper"], 6),
            "delta_w_bound_holds": diag_e8["delta_w_actual_fro_error"] <= diag_e8["delta_w_certified_fro_error_upper"],
            "rankme_exact": round(float(iso_exact.rankme), 4),
            "rankme_isometric_e8": round(float(iso_e8.rankme), 4),
            "rankme_preservation_ratio": round(float(iso_e8.rankme) / max(float(iso_exact.rankme), 1e-12), 6),
            "negative_controls": {
                "sha256_tamper_rejected": (not neg_sha_ok) and neg_sha_reason == "sha256_mismatch",
                "forged_off_e8_rejected": (not neg_lat_ok) and neg_lat_reason == "non_lattice_codeword",
            },
        },
        "certified_e8_embedding_trap_gate": {
            "embedding_dim": emb_dim,
            "n_samples": n_samples,
            "per_vector_certified": {
                "rate_bits_per_dim": round(audit_per_vec.rate_bits_per_dim, 4),
                "compression_ratio_vs_fp32": round(audit_per_vec.compression_ratio_vs_fp32, 3),
                "certified_decision_fraction": round(audit_per_vec.certified_decision_fraction, 4),
                "escalated_exact_count": audit_per_vec.escalated_exact_count,
                "false_verdict_flips": audit_per_vec.false_verdict_flips,
                "zero_flips_verified": audit_per_vec.zero_flips_verified,
            },
            "universal_e8_bound_certified": {
                "compression_ratio_vs_fp32": round(audit_univ.compression_ratio_vs_fp32, 3),
                "certified_decision_fraction": round(audit_univ.certified_decision_fraction, 4),
                "false_verdict_flips": audit_univ.false_verdict_flips,
                "zero_flips_verified": audit_univ.zero_flips_verified,
            },
            "negative_control_eps_div_20": {
                "false_verdict_flips": audit_neg.false_verdict_flips,
                "control_detected_flips": audit_neg.false_verdict_flips > 0,
            },
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run isometric ker(V_0) E8 and zero-flip E8 trap gate benchmarks.")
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
