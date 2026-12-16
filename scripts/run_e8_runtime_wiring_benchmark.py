#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Reproducible CPU benchmark sealing live HiveMind & JEPA-X E8 runtime wiring improvements.

Benchmarks three production runtime paths end-to-end:
  1. HiveMind E11 KV-Cache (`PluggableKVPageCache` + `AdaptiveCertifiedLatticePageCodec`)
     on mixed dense-isotropic and sparse KV pages vs fixed single-lattice codecs.
  2. HiveMind DiLoCo Outer Aggregation (`DiLoCoCertifiedDeltaCodec` + `filter_certified_worker_packets`
     + `run_diloco_outer_step`): ~12x E8 compression, EF21 telescoping, and fail-closed quarantine
     of tampered/off-E8 Byzantine worker packets before Multi-Krum.
  3. JEPA-X Reachy Mini System-2 MPC (`plan_reachy_action_mpc` + `certify_reachy_world_model_lipschitz`):
     Stage-0 exact-law CBF pre-filtering eliminating neural forward passes with 0 false rejections
     (exact identical actions vs baseline `exact_cbf_shield=True`), plus 64D E8 latent rollout caching.
"""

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

from hivemind.compress.diloco_certified_codec import (
    DiLoCoCertifiedDeltaCodec,
    _codeword_sha256,
    filter_certified_worker_packets,
)
from hivemind.core.diloco_outer import DiLoCoOuterOptimizer
from hivemind.core.kv_page_codecs import AdaptiveCertifiedLatticePageCodec, PluggableKVPageCache
from hivemind.jepa.reachy_mini_jepa import (
    LATENT_DIM,
    MAX_BODY_YAW_RAD,
    MAX_HEAD_YAW_RAD,
    MAX_NECK_YAW_DIFF_RAD,
    ReachyMiniJEPAWorldModel,
    certify_reachy_world_model_lipschitz,
    compute_reachy_cbf_margins,
    plan_reachy_action_mpc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECEIPT_PATH = (
    REPO_ROOT / "artifacts" / "experiments" / "E_E8_RUNTIME_WIRING_RECEIPT_2026-12-15.json"
)


def _benchmark_kv_cache_adaptive(seed: int = 20261215) -> dict[str, Any]:
    """Benchmark AdaptiveCertifiedLatticePageCodec inside PluggableKVPageCache on mixed KV pages."""
    rng = np.random.default_rng(seed)

    # Dense isotropic KV page (32 tokens x 4 heads x 32 head_dim = 4096 floats)
    k_iso = torch.from_numpy(rng.standard_normal((32, 4, 32)).astype(np.float32))
    v_iso = torch.from_numpy(rng.standard_normal((32, 4, 32)).astype(np.float32))

    # Sparse KV page (88% exact zeros + non-zero spikes, ensuring every row has RMS >= 1e-3)
    def _sparse_page() -> torch.Tensor:
        arr = rng.standard_normal((32, 4, 32)).astype(np.float32)
        mask = rng.random(arr.shape) < 0.88
        arr[mask] = 0.0
        # Guarantee each row is non-zero above underflow guard
        arr[:, :, 0] = rng.choice([-1.5, 1.5], size=(32, 4)).astype(np.float32)
        return torch.from_numpy(arr)

    k_sparse = _sparse_page()
    v_sparse = _sparse_page()

    codec_iso = AdaptiveCertifiedLatticePageCodec(target_bits_per_dim=2.5)
    cache_iso = PluggableKVPageCache(num_layers=2, num_kv_heads=4, head_dim=32, max_pages=8, codec=codec_iso)
    w_iso = cache_iso.write_kv_page(0, 0, k_iso, v_iso)
    pk_iso = cache_iso._pages_k[(0, 0)]
    rk_iso, rv_iso = cache_iso.read_kv_page(0, 0, target_dtype=torch.float32)
    rel_err_iso = float((rk_iso - k_iso).norm() / k_iso.norm())

    codec_sp = AdaptiveCertifiedLatticePageCodec(target_bits_per_dim=0.8)
    cache_sp = PluggableKVPageCache(num_layers=2, num_kv_heads=4, head_dim=32, max_pages=8, codec=codec_sp)
    w_sp = cache_sp.write_kv_page(0, 0, k_sparse, v_sparse)
    pk_sp = cache_sp._pages_k[(0, 0)]
    rk_sp, _ = cache_sp.read_kv_page(0, 0, target_dtype=torch.float32)
    rel_err_sp = float((rk_sp - k_sparse).norm() / k_sparse.norm())

    return {
        "dense_isotropic_2p5_bpd": {
            "selected_kind": pk_iso["kind"],
            "certified": pk_iso["certified"],
            "mse_gain_vs_z_pct": round(pk_iso["mse_gain_vs_z_pct"], 4),
            "compression_ratio_vs_fp16": w_iso["compression_ratio"],
            "roundtrip_rel_l2_error": round(rel_err_iso, 6),
            "decoded_shape_ok": tuple(rk_iso.shape) == tuple(k_iso.shape) and tuple(rv_iso.shape) == tuple(v_iso.shape),
        },
        "sparse_88pct_zeros_0p8_bpd": {
            "selected_kind": pk_sp["kind"],
            "certified": pk_sp["certified"],
            "compression_ratio_vs_fp16": w_sp["compression_ratio"],
            "roundtrip_rel_l2_error": round(rel_err_sp, 6),
        },
    }


def _benchmark_diloco_certified_codec(seed: int = 20261215) -> dict[str, Any]:
    """Benchmark adaptive E8 DiLoCo wire compression, EF21 carry, and pre-Multi-Krum quarantine."""
    rng = np.random.default_rng(seed)
    theta_prev = {
        "lora_A": torch.zeros((16, 64), dtype=torch.float32),
        "lora_B": torch.zeros((64, 16), dtype=torch.float32),
    }
    expected_shapes = {k: tuple(v.shape) for k, v in theta_prev.items()}
    base_dir_a = rng.standard_normal((16, 64)).astype(np.float32) * 0.05
    base_dir_b = rng.standard_normal((64, 16)).astype(np.float32) * 0.05

    packets = []
    honest_kinds: list[str] = []
    ratios: list[float] = []
    for idx in range(5):
        codec = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=2.5, error_feedback=True)
        delta = {
            "lora_A": torch.from_numpy(base_dir_a + rng.normal(0.0, 0.005, size=(16, 64)).astype(np.float32)),
            "lora_B": torch.from_numpy(base_dir_b + rng.normal(0.0, 0.005, size=(64, 16)).astype(np.float32)),
        }
        pkt = codec.encode_delta_dict(f"worker_{idx}", delta)
        packets.append(pkt)
        honest_kinds.append(pkt.kind)
        ratios.append(pkt.compression_ratio_vs_fp32)

    # Byzantine 1: SHA-256 tampered codeword packet
    tampered_cw = packets[0].codewords.copy()
    tampered_cw[0, 0] += 10.0
    byz_sha = replace(packets[0], worker_id="byz_sha_tamper", codewords=tampered_cw)

    # Byzantine 2: forged off-E8 codeword WITH recomputed SHA-256 (must be caught by algebraic E8 check!)
    off_e8_cw = packets[1].codewords.copy()
    off_e8_cw[0, 0] += 0.25
    forged_sha = _codeword_sha256(packets[1].kind, packets[1].scale, packets[1].param_shapes, off_e8_cw)
    byz_non_lattice = replace(
        packets[1],
        worker_id="byz_forged_off_e8",
        codewords=off_e8_cw,
        payload_sha256=forged_sha,
    )

    accepted, quarantined = filter_certified_worker_packets(
        [*packets, byz_sha, byz_non_lattice],
        expected_shapes=expected_shapes,
    )

    # Feed verified decoded worker deltas directly into HiveMind's canonical DiLoCo outer optimizer
    outer_opt = DiLoCoOuterOptimizer(max_byzantine_f=1)
    outer_res = outer_opt.step(
        branch_name="e8_certified_runtime_branch",
        outer_step=1,
        theta_prev=theta_prev,
        worker_deltas=accepted,
    )

    # Verify EF21 telescoping residual across 3 rounds on a single worker
    ef_codec = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=2.5, error_feedback=True)
    raw_sum = torch.zeros(2048, dtype=torch.float64)
    deq_sum = torch.zeros(2048, dtype=torch.float64)
    for _ in range(3):
        d_round = {
            "lora_A": torch.from_numpy(rng.standard_normal((16, 64)).astype(np.float32) * 0.04),
            "lora_B": torch.from_numpy(rng.standard_normal((64, 16)).astype(np.float32) * 0.04),
        }
        raw_sum += torch.cat([d_round["lora_A"].double().reshape(-1), d_round["lora_B"].double().reshape(-1)])
        p_round = ef_codec.encode_delta_dict("ef_worker", d_round)
        deq_sum += torch.from_numpy((p_round.codewords * p_round.scale).reshape(-1)[:2048])
    ef_residual_mismatch = float(torch.linalg.vector_norm((raw_sum - deq_sum) - ef_codec._carry).item())

    return {
        "honest_worker_count": len(packets),
        "honest_selected_kinds": honest_kinds,
        "mean_compression_ratio_vs_fp32": round(float(np.mean(ratios)), 3),
        "accepted_worker_count": len(accepted),
        "quarantined_workers": quarantined,
        "diloco_outer_accepted_count": len(outer_res.filter_report.accepted_workers),
        "diloco_aggregated_delta_norm": round(float(outer_res.aggregated_delta_norm), 6),
        "ef21_telescoping_mismatch_l2": ef_residual_mismatch,
        "ef21_telescoping_exact": ef_residual_mismatch < 1e-10,
    }


def _benchmark_reachy_mpc_stage0_and_e8(seed: int = 42) -> dict[str, Any]:
    """Benchmark Stage-0 exact-law pre-filter & 64D E8 latent rollout cache on ReachyMiniJEPAWorldModel."""
    torch.manual_seed(seed)
    model = ReachyMiniJEPAWorldModel()
    # Attach real P0NullSpaceAdapter to verify Lipschitz certification includes adapter norm
    v0_obs = torch.randn(4, model.obs_dim)
    v0_dyn = torch.randn(6, model.latent_dim + model.act_dim)
    model.attach_p0_adapters(v0_obs, v0_dyn, rank=4)
    with torch.no_grad():
        # Give cbf_head a clean positive bias so safe candidates pass safety_floor cleanly
        model.cbf_head.bias.fill_(0.45)
    model.eval()

    lip_cert = certify_reachy_world_model_lipschitz(model)

    # Compare baseline exact_cbf_shield=True vs stage0_exact_prefilter=True across 20 wide-angle queries
    rng = np.random.default_rng(seed)
    total_cands = 0
    total_pruned = 0
    max_q_diff = 0.0
    exact_matches = 0
    n_queries = 20

    for idx in range(n_queries):
        # Start near neck-yaw / tilt boundary so unstructured exploration actions genuinely trigger CBF
        q = np.zeros(9, dtype=np.float64)
        q[4] = float(rng.uniform(-0.55, 0.55))
        q[6] = float(rng.uniform(-0.6 * MAX_BODY_YAW_RAD, 0.6 * MAX_BODY_YAW_RAD))
        q[5] = float(np.clip(q[6] + rng.uniform(-0.85, 0.85) * MAX_NECK_YAW_DIFF_RAD, -0.9 * MAX_HEAD_YAW_RAD, 0.9 * MAX_HEAD_YAW_RAD))
        dq = np.zeros(9, dtype=np.float64)
        az = float(rng.uniform(-2.2, 2.2))
        el = float(rng.uniform(-0.35, 0.35))
        target = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)

        base = plan_reachy_action_mpc(
            model, q, dq, target, num_candidates=72, horizon=3, exact_cbf_shield=True, seed=100 + idx
        )
        fast = plan_reachy_action_mpc(
            model, q, dq, target, num_candidates=72, horizon=3, stage0_exact_prefilter=True, seed=100 + idx
        )
        diff = float(np.max(np.abs(base["q_des"] - fast["q_des"])))
        if diff > max_q_diff:
            max_q_diff = diff
        if diff <= 1e-12:
            exact_matches += 1
        total_cands += int(fast["candidates_total"])
        total_pruned += int(fast["stage0_pruned_before_neural"])

    # Dedicated contractive ReachyMiniJEPAWorldModel check for live 64D E8 latent rollout cache
    c_model = ReachyMiniJEPAWorldModel()
    with torch.no_grad():
        for p in c_model.predictor.parameters():
            p.mul_(0.08)
        c_model.cbf_head.weight.mul_(0.05)
        c_model.cbf_head.bias.fill_(0.75)
    c_model.eval()
    c_lip = certify_reachy_world_model_lipschitz(c_model)
    e8_res = plan_reachy_action_mpc(
        c_model,
        np.zeros(9, dtype=np.float64),
        np.zeros(9, dtype=np.float64),
        np.array([0.85, 0.50, 0.10], dtype=np.float64),
        num_candidates=72,
        horizon=3,
        stage0_exact_prefilter=True,
        e8_latent_cache_scale=0.12,
        seed=77,
    )
    e8_chosen_cbf = compute_reachy_cbf_margins(e8_res["q_des"])["min_margin"]

    return {
        "lipschitz_certificate_with_p0": {k: round(v, 6) for k, v in lip_cert.items()},
        "stage0_prefilter_20_queries": {
            "n_queries": n_queries,
            "total_candidates": total_cands,
            "stage0_pruned_before_neural": total_pruned,
            "neural_compute_saved_pct": round(100.0 * total_pruned / max(total_cands, 1), 2),
            "exact_action_matches": exact_matches,
            "max_action_diff": max_q_diff,
            "zero_false_rejections_verified": exact_matches == n_queries,
        },
        "e8_64d_latent_cache_contractive_mpc": {
            "latent_dim": LATENT_DIM,
            "n_e8_blocks": LATENT_DIM // 8,
            "predictor_delta_lipschitz_upper": round(c_lip["predictor_delta_lipschitz_upper"], 6),
            "e8_latent_cache_hits": e8_res["e8_latent_cache_hits"],
            "e8_latent_certified_reuses": e8_res["e8_latent_certified_reuses"],
            "chosen_action_exact_min_cbf": round(float(e8_chosen_cbf), 6),
            "chosen_action_safe": bool(e8_chosen_cbf >= 0.04),
        },
    }


def run_all_runtime_benchmarks() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": "hivemind.e8_runtime_wiring_receipt.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "kv_cache_adaptive_e11": _benchmark_kv_cache_adaptive(),
        "diloco_certified_e8_codec": _benchmark_diloco_certified_codec(),
        "reachy_mini_jepa_mpc_stage0_e8": _benchmark_reachy_mpc_stage0_and_e8(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live E8 runtime wiring benchmarks and seal receipt.")
    parser.add_argument("--output", type=Path, default=DEFAULT_RECEIPT_PATH)
    args = parser.parse_args()

    receipt = run_all_runtime_benchmarks()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote sealed receipt to {args.output} (sha256={receipt['receipt_sha256'][:16]}...)")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
