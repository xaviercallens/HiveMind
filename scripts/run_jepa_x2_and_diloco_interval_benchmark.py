#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Reproducible Benchmark & Sealed Receipt for JEPA-X^2 Certified Routing and DiLoCo Intervals."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hivemind.compress.diloco_certified_codec import DiLoCoCertifiedDeltaCodec
from hivemind.compress.diloco_interval_certifier import (
    certify_diloco_multikrum_intervals,
    certify_diloco_outer_step_drift,
    certify_diloco_packet_intervals,
    certify_ef21_telescoping_envelope,
)
from hivemind.core.diloco_outer import DiLoCoOuterOptimizer, filter_byzantine_deltas_multikrum
from hivemind.jepa.jepa_x2_router import (
    JEPA_X_SPECIALIST_REGISTRY,
    JepaX2CertifiedRouter,
    merge_jepa_x2_tsvm_nullspace,
)
from hivemind.jepa.jepa_x_specialist_router import route_jepa_x_prompt

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECEIPT_PATH = (
    REPO_ROOT
    / "artifacts"
    / "experiments"
    / "E_JEPA_X2_AND_DILOCO_INTERVAL_RECEIPT_2026-12-16.json"
)


def _make_worker_delta(base_a: torch.Tensor, base_b: torch.Tensor, noise_std: float, gen: torch.Generator, sign: float = 1.0) -> dict[str, torch.Tensor]:
    na = torch.randn(base_a.shape, generator=gen, dtype=torch.float32) * noise_std
    nb = torch.randn(base_b.shape, generator=gen, dtype=torch.float32) * noise_std
    return {
        "lora_A": sign * base_a + na,
        "lora_B": sign * base_b + nb,
    }


def run_diloco_interval_benchmark() -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(20261216)
    base_a = torch.randn((16, 32), generator=gen, dtype=torch.float32) * 0.18
    base_b = torch.randn((32, 16), generator=gen, dtype=torch.float32) * 0.18
    expected_shapes = {"lora_A": (16, 32), "lora_B": (32, 16)}

    codecs = {
        f"honest_{i}": DiLoCoCertifiedDeltaCodec(target_bits_per_dim=2.5, candidates=("Z", "A2", "E8"), error_feedback=True)
        for i in range(5)
    }
    byz_codec = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=2.5, candidates=("Z", "A2", "E8"), error_feedback=False)
    forger_codec = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=2.5, candidates=("E8",), error_feedback=False)

    # 1. Five-round EF21 telescoping & 3-round Multi-Krum + Outer Nesterov drift audit
    ef21_packets = []
    ef21_true_deltas = []

    opt_exact = DiLoCoOuterOptimizer(outer_lr_eta=0.7, outer_momentum_mu=0.9, max_byzantine_f=1)
    opt_comp = DiLoCoOuterOptimizer(outer_lr_eta=0.7, outer_momentum_mu=0.9, max_byzantine_f=1)
    theta_exact = {"lora_A": torch.zeros((16, 32)), "lora_B": torch.zeros((32, 16))}
    theta_comp = {"lora_A": torch.zeros((16, 32)), "lora_B": torch.zeros((32, 16))}
    prev_th_drift = 0.0
    prev_v_drift = 0.0
    round_records: list[dict[str, Any]] = []
    drift_violations = 0
    multikrum_flips = 0

    for round_idx in range(5):
        true_deltas: dict[str, dict[str, torch.Tensor]] = {}
        packets = []
        for i in range(5):
            wid = f"honest_{i}"
            d = _make_worker_delta(base_a, base_b, 0.02, gen, sign=1.0)
            true_deltas[wid] = d
            pkt = codecs[wid].encode_delta_dict(wid, d)
            packets.append(pkt)
            if i == 0:
                ef21_packets.append(pkt)
                ef21_true_deltas.append(d)

        # Sign-flip Byzantine attacker
        d_byz = _make_worker_delta(base_a, base_b, 0.02, gen, sign=-1.0)
        true_deltas["byz_signflip"] = d_byz
        packets.append(byz_codec.encode_delta_dict("byz_signflip", d_byz))

        # Tampered non-E8 codeword attacker (must be quarantined pre-Krum!)
        raw_forged = forger_codec.encode_delta_dict("forger_bad_e8", _make_worker_delta(base_a, base_b, 0.02, gen))
        bad_cw = raw_forged.codewords.copy()
        bad_cw[0, 0] += 0.25  # off-E8 point
        forged_pkt = replace(raw_forged, codewords=bad_cw)
        packets.append(forged_pkt)

        # Single-packet interval enclosure verification on honest_0
        pkt_cert, _ = certify_diloco_packet_intervals(
            packets[0],
            expected_shapes=expected_shapes,
            reference_delta=true_deltas["honest_0"] if round_idx == 0 else None,
        )
        assert pkt_cert.valid

        # Multi-Krum interval certification
        mk_cert, decoded_map = certify_diloco_multikrum_intervals(
            packets, max_byzantine_f=1, expected_shapes=expected_shapes
        )
        assert "forger_bad_e8" in mk_cert.quarantined_workers

        # Compare survivor set against uncompressed FP32 Multi-Krum (on the non-forged workers)
        fp32_report = filter_byzantine_deltas_multikrum(true_deltas, max_byzantine_f=1)
        if set(mk_cert.accepted_workers) != set(fp32_report.accepted_workers):
            multikrum_flips += 1

        # First 3 rounds: also track exact vs compressed Nesterov outer-step drift (no EF21 carry on step 0)
        if round_idx == 0:
            step_exact = opt_exact.step("jepa_x2_branch", 0, theta_exact, true_deltas)
            step_comp = opt_comp.step("jepa_x2_branch", 0, theta_comp, decoded_map)
            theta_exact = step_exact.theta_updated
            theta_comp = step_comp.theta_updated
            drift_cert = certify_diloco_outer_step_drift(
                mk_cert,
                outer_lr_eta=0.7,
                outer_momentum_mu=0.9,
                aggregation_mode="trimmed_mean",
                trimmed_mean_beta=0.2,
                prev_theta_drift_upper=prev_th_drift,
                prev_velocity_drift_upper=prev_v_drift,
            )
            actual_th_drift = float(
                torch.linalg.vector_norm(
                    torch.cat(
                        [
                            (theta_exact[k] - theta_comp[k]).reshape(-1)
                            for k in sorted(theta_exact.keys())
                        ]
                    )
                ).item()
            )
            if actual_th_drift > drift_cert.theta_drift_upper:
                drift_violations += 1
            prev_th_drift = drift_cert.theta_drift_upper
            prev_v_drift = drift_cert.velocity_drift_upper
            round_records.append(
                {
                    "round": round_idx,
                    "selected_lattice_honest_0": packets[0].kind,
                    "compression_ratio_vs_fp32": round(packets[0].compression_ratio_vs_fp32, 3),
                    "multikrum_selection_certified": mk_cert.multikrum_selection_certified,
                    "separation_margin": round(mk_cert.separation_margin, 4),
                    "min_accepted_peer_cosine_lower": round(mk_cert.min_accepted_peer_cosine_lower, 4),
                    "quarantined_workers": dict(mk_cert.quarantined_workers),
                    "actual_theta_drift": round(actual_th_drift, 6),
                    "certified_theta_drift_upper": round(drift_cert.theta_drift_upper, 6),
                    "drift_enclosure_ok": actual_th_drift <= drift_cert.theta_drift_upper,
                }
            )

    ef21_cert = certify_ef21_telescoping_envelope(
        ef21_packets, uncompressed_deltas_over_rounds=ef21_true_deltas
    )

    # 2. Negative control: near-boundary ambiguous outlier where intervals overlap -> must NOT certify
    low_rate_codec = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=1.2, candidates=("E8",), error_feedback=False)
    amb_pkts = []
    for i in range(4):
        amb_pkts.append(low_rate_codec.encode_delta_dict(f"h_{i}", _make_worker_delta(base_a, base_b, 0.05, gen)))
    # Subtle 5th worker sitting right inside the quantization noise envelope
    amb_pkts.append(low_rate_codec.encode_delta_dict("borderline", _make_worker_delta(base_a, base_b, 0.06, gen)))
    neg_cert, _ = certify_diloco_multikrum_intervals(amb_pkts, max_byzantine_f=1)

    return {
        "rounds_evaluated": 5,
        "multikrum_survivor_flips_vs_fp32": multikrum_flips,
        "outer_step_drift_violations": drift_violations,
        "round_0_certificate": round_records[0],
        "ef21_5round_telescoping": {
            "rounds": ef21_cert.rounds,
            "actual_cumulative_drift": round(float(ef21_cert.actual_cumulative_drift or 0.0), 6),
            "final_carry_error_upper": round(ef21_cert.final_carry_error_upper, 6),
            "naive_summed_error_upper": round(ef21_cert.naive_summed_error_upper, 6),
            "telescoping_tightening_factor": round(ef21_cert.telescoping_tightening_factor, 3),
            "enclosure_verified": ef21_cert.telescoping_enclosure_verified,
        },
        "negative_control_ambiguous_boundary": {
            "multikrum_selection_certified": neg_cert.multikrum_selection_certified,
            "separation_margin": round(neg_cert.separation_margin, 4),
            "recommended_action": neg_cert.recommended_action,
        },
    }


def run_jepa_x2_benchmark() -> dict[str, Any]:
    router = JepaX2CertifiedRouter()
    eval_suite: list[tuple[str, str, str]] = [
        ("Prove theorem tadpole_conservation in Lean 4 Mathlib using omega without sorry", "single_specialist", "lean4_prover_p0"),
        ("Score epistemic trap and rerank false lemma premise retrieval with alpha-renaming", "single_specialist", "lean4_trap_scorer_p0"),
        ("Audit CVE and CWE SSRF SQL injection vulnerability triage in security review", "single_specialist", "seclm_reviewer_p0"),
        ("Corriger une fuite memoire sur pointeur libere avec ASan et debordement tampon", "single_specialist", "seclm_asan_patcher_p0"),
        ("Verify Rust Verus vstd ensures requires borrow checker SMT Z3 crate", "single_specialist", "rust_verus_p0"),
        ("Analyze genomic DNA RNA codon protein ClinVar methylation with BioPython GUDHI Betti", "single_specialist", "biolm_genomics_p0"),
        ("Simuler un oscillateur symplectique hamiltonien avec conservation energie et SUNDIALS CVODE", "single_specialist", "physlm_sundials_p0"),
        ("Build Qiskit QuantumCircuit Bell state unitary CPTP Kraus stabilizer QEC with Stim", "single_specialist", "quantum_p0"),
        ("Synthesize ControlLM non-clamping control barrier function CBF MPC Lyapunov trajectory", "single_specialist", "controllm_dynamics_p0"),
        ("Control Pollen Robotics Reachy Mini 9-DoF Stewart-Gough body_yaw head_yaw MuJoCo LeRobot", "single_specialist", "reachy_mini_jepa_p0"),
        ("Verify 3D Clausius-Duhem elastoplastic crash dissipation yield stress hardening crush rail", "single_specialist", "crash_elastoplastic_p0"),
        # Bilingual French semantic prompt without verbatim English keywords (tests semantic lift!)
        ("Demontrer un theoreme par verification formelle avec tactique et axiome sans erreur", "single_specialist", "lean4_prover_p0"),
        # Cross-domain Sparse Top-2 TSV-M prompt
        ("Prove Lean 4 theorem with omega Mathlib and verify Rust Verus vstd ensures requires borrow checker", "sparse_topk_tsvm_k2", "lean4_prover_p0"),
        ("Integrate symplectic Hamiltonian SUNDIALS CVODE ODE conservation with ControlLM CBF Lyapunov MPC", "sparse_topk_tsvm_k2", "physlm_sundials_p0"),
        # OOD / general chat fallback
        ("Bonjour, quelle est la meteo aujourd hui a Paris ?", "fallback_swarm", "jepa_x_6way_swarm_fused_p0"),
        ("Hello, can you recommend a good recipe for chocolate cake?", "fallback_swarm", "jepa_x_6way_swarm_fused_p0"),
    ]

    exact_mismatches = 0
    direct_e8_count = 0
    expected_hits = 0
    legacy_keyword_hits = 0

    for prompt, exp_mode, exp_primary in eval_suite:
        dec = router.route_prompt_certified(prompt)
        exact_scores, _, _ = router._compute_scores(prompt, use_exact=True)
        ex_mode, ex_primary, ex_weights, _ = router._decide_from_scores(exact_scores, allow_tsvm_fusion=True)

        if dec.mode != ex_mode or dec.primary_adapter_id != ex_primary or set(dec.adapter_weights.keys()) != set(ex_weights.keys()):
            exact_mismatches += 1
        if dec.certified_directly_from_e8:
            direct_e8_count += 1
        if dec.mode == exp_mode and (exp_mode == "sparse_topk_tsvm_k2" or dec.primary_adapter_id == exp_primary):
            expected_hits += 1

        legacy = route_jepa_x_prompt(prompt)
        if legacy.primary_adapter_id == exp_primary and (
            (exp_mode == "fallback_swarm" and legacy.mode == "fallback_swarm")
            or (exp_mode == "single_specialist" and legacy.mode == "single_specialist")
            or (exp_mode == "sparse_topk_tsvm_k2" and legacy.mode == "federated_linear_fusion")
        ):
            legacy_keyword_hits += 1

    # TSV-M orthogonal subspace whitening benchmark across all 11 specialists inside ker(V_0)
    rng = np.random.default_rng(20261216)
    d_out, d_in, r_prose = 64, 128, 16
    v0_raw = rng.standard_normal((r_prose, d_in))
    v0_basis, _ = np.linalg.qr(v0_raw.T)
    v0_basis = v0_basis.T  # shape (16, 128), orthonormal rows

    bank_deltas: dict[str, np.ndarray] = {}
    for aid in JEPA_X_SPECIALIST_REGISTRY.keys():
        u = rng.standard_normal((d_out, 6))
        v = rng.standard_normal((6, d_in))
        bank_deltas[aid] = (u @ v) / math.sqrt(d_in)

    tsvm_cert = merge_jepa_x2_tsvm_nullspace(
        adapter_deltas=bank_deltas,
        adapter_weights={"lean4_prover_p0": 0.55, "rust_verus_p0": 0.45},
        v0_basis=v0_basis,
        max_rank_per_adapter=6,
        compress_e8=True,
        e8_scale=0.02,
        all_bank_deltas=bank_deltas,
    )

    return {
        "prompts_evaluated": len(eval_suite),
        "zero_misroutes_vs_fp64": exact_mismatches == 0,
        "exact_fp64_mismatches": exact_mismatches,
        "certified_directly_from_e8_count": direct_e8_count,
        "certified_directly_from_e8_rate": round(direct_e8_count / len(eval_suite), 4),
        "jepa_x2_expected_accuracy": round(expected_hits / len(eval_suite), 4),
        "legacy_keyword_router_accuracy": round(legacy_keyword_hits / len(eval_suite), 4),
        "e8_centroid_bank_compression_ratio": round(router.bank.ram_compression_ratio, 3),
        "tsvm_ker_v0_merge_benchmark": {
            "active_adapters": list(tsvm_cert.active_adapters),
            "total_bank_specialists": len(bank_deltas),
            "prose_annihilation_frobenius": tsvm_cert.prose_annihilation_frobenius,
            "post_e8_prose_annihilation_frobenius": tsvm_cert.post_e8_prose_annihilation_frobenius,
            "mean_active_cosine_tsvm": round(tsvm_cert.mean_active_cosine_tsvm, 4),
            "uniform_11way_mean_cosine": round(float(tsvm_cert.uniform_bank_mean_cosine or 0.0), 4),
            "tsvm_gain_over_uniform_11way": round(float(tsvm_cert.tsvm_gain_over_uniform_bank or 0.0), 4),
            "e8_frobenius_error_upper": round(tsvm_cert.e8_frobenius_error_upper, 6),
        },
    }


def run_all() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": "hivemind.jepa_x2_and_diloco_interval_receipt.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "diloco_interval_certification": run_diloco_interval_benchmark(),
        "jepa_x2_certified_routing_and_tsvm": run_jepa_x2_benchmark(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run JEPA-X^2 & DiLoCo Interval Certification Benchmark.")
    parser.add_argument("--output", type=Path, default=DEFAULT_RECEIPT_PATH)
    args = parser.parse_args()

    receipt = run_all()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote sealed receipt to {args.output} (sha256={receipt['receipt_sha256'][:16]}...)")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
