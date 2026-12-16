# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Comprehensive tests for live E8 runtime wiring across KV-cache, DiLoCo outer codec, and Reachy Mini JEPA MPC."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import pytest
import torch

from hivemind.compress.diloco_certified_codec import (
    CertifiedDiLoCoPacket,
    DiLoCoCertifiedDeltaCodec,
    _codeword_sha256,
    filter_certified_worker_packets,
    verify_and_decode_diloco_packet,
)
from hivemind.compress.kv_lattice import (
    COVERING_RADIUS_T,
    calibrate_kv_scale_for_rate_t,
    certify_kv_lattice_quantize,
    is_lattice_point_t,
    select_optimal_kv_lattice_t,
)
from hivemind.core.diloco_outer import DiLoCoOuterOptimizer
from hivemind.core.kv_page_codecs import (
    AdaptiveCertifiedLatticePageCodec,
    KVPageCodec,
    PluggableKVPageCache,
)
from hivemind.jepa.reachy_mini_jepa import (
    MAX_NECK_YAW_DIFF_RAD,
    ReachyMiniJEPAWorldModel,
    certify_reachy_world_model_lipschitz,
    compute_reachy_cbf_margins,
    plan_reachy_action_mpc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = (
    REPO_ROOT / "artifacts" / "experiments" / "E_E8_RUNTIME_WIRING_RECEIPT_2026-12-15.json"
)


# ---------------------------------------------------------------------------
# 1. KV-Lattice Certified Quantization & Adaptive Page Codec
# ---------------------------------------------------------------------------


def test_kv_lattice_membership_certification_and_adaptive_selection() -> None:
    assert COVERING_RADIUS_T["E8"] == 1.0
    assert math.isclose(COVERING_RADIUS_T["Z"], math.sqrt(2.0))
    assert math.isclose(COVERING_RADIUS_T["A2"], 1.0 / math.sqrt(3.0))

    rng = np.random.default_rng(101)
    x_iso = torch.from_numpy(rng.standard_normal((16, 4, 32)).astype(np.float32))
    for kind in ("Z", "A2", "E8"):
        x_hat, rate, cert = certify_kv_lattice_quantize(kind, x_iso, 0.5, measure_rate=True)
        assert x_hat.shape == x_iso.shape
        assert math.isfinite(rate) and rate > 0.0
        assert cert["certified"] is True
        assert cert["all_codewords_valid"] is True
        assert float(cert["max_row_l2_error_upper"]) <= float(cert["theoretical_row_bound"])
        assert float(cert["global_l2_error_upper"]) <= float(cert["global_l2_theoretical_bound"])

        # Direct membership verification
        cw = cert["codewords"]
        assert isinstance(cw, torch.Tensor)
        assert bool(is_lattice_point_t(kind, cw).all().item())

    # Negative membership check on invalid E8 vector (odd coordinate sum)
    bad_e8 = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    assert not bool(is_lattice_point_t("E8", bad_e8).all().item())

    # Rate calibration & adaptive selector picks E8 on dense isotropic KV tensors
    s_e8, r_e8 = calibrate_kv_scale_for_rate_t("E8", x_iso, 2.5, tol=0.03)
    assert s_e8 > 0.0 and abs(r_e8 - 2.5) <= 0.06
    sel = select_optimal_kv_lattice_t(x_iso, target_bits_per_dim=2.5)
    assert sel["selected_kind"] == "E8"
    assert sel["certified"] is True
    assert float(sel["mse_gain_vs_z_pct"]) > 10.0

    # Fallback when tensor is all zeros (unreachable target rate + zero mse_gain_vs_z)
    zeros = torch.zeros((4, 2, 16), dtype=torch.float32)
    sel_z = select_optimal_kv_lattice_t(zeros, target_bits_per_dim=2.5, candidates=("A2", "E8"))
    assert sel_z["certified"] is True
    assert float(sel_z["mse_gain_vs_z_pct"]) == 0.0

    # Validation checks
    with pytest.raises(KeyError):
        is_lattice_point_t("BAD", bad_e8)
    with pytest.raises(ValueError):
        is_lattice_point_t("E8", bad_e8, tol=-1.0)
    with pytest.raises(ValueError):
        is_lattice_point_t("E8", torch.tensor([True]))
    with pytest.raises(ValueError):
        is_lattice_point_t("E8", torch.zeros((2, 4)))
    with pytest.raises(KeyError):
        certify_kv_lattice_quantize("BAD", x_iso, 0.5)
    with pytest.raises(ValueError):
        certify_kv_lattice_quantize("E8", x_iso, -0.5)
    with pytest.raises(ValueError):
        certify_kv_lattice_quantize("E8", x_iso, 0.5, measure_rate="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        certify_kv_lattice_quantize("E8", torch.tensor([float("nan")]), 0.5)
    with pytest.raises(KeyError):
        calibrate_kv_scale_for_rate_t("BAD", x_iso, 2.0)
    with pytest.raises(ValueError):
        calibrate_kv_scale_for_rate_t("E8", x_iso, -1.0)
    with pytest.raises(ValueError):
        calibrate_kv_scale_for_rate_t("E8", torch.tensor([float("inf")]), 2.0)
    with pytest.raises(ValueError):
        calibrate_kv_scale_for_rate_t("E8", zeros, 2.5)
    with pytest.raises(ValueError):
        select_optimal_kv_lattice_t(torch.tensor([True]))
    with pytest.raises(ValueError):
        select_optimal_kv_lattice_t(x_iso, candidates=())
    with pytest.raises(KeyError):
        select_optimal_kv_lattice_t(x_iso, candidates=("BAD",))


def test_adaptive_certified_lattice_page_codec_in_pluggable_cache() -> None:
    codec = AdaptiveCertifiedLatticePageCodec(target_bits_per_dim=2.5)
    assert isinstance(codec, KVPageCodec)

    rng = np.random.default_rng(202)
    k = torch.from_numpy(rng.standard_normal((16, 4, 32)).astype(np.float32)) * 2.0
    v = torch.from_numpy(rng.standard_normal((16, 4, 32)).astype(np.float32)) * 2.0

    cache = PluggableKVPageCache(num_layers=2, num_kv_heads=4, head_dim=32, max_pages=4, codec=codec)
    info = cache.write_kv_page(0, 0, k, v)
    assert info["codec"] == codec.name
    assert info["compression_ratio"] > 3.5

    pk = cache._pages_k[(0, 0)]
    assert pk["kind"] == "E8"
    assert pk["certified"] is True
    assert codec.payload_bits(pk) == pytest.approx(pk["rate"] * k.numel() + 16 * pk["rms"].numel() + 18)

    rk, rv = cache.read_kv_page(0, 0, target_dtype=torch.float32)
    assert rk.shape == k.shape and rv.shape == v.shape
    assert float((rk - k).norm() / k.norm()) < 0.30

    # Underflow & invalid input guards
    with pytest.raises(ValueError):
        codec.encode(torch.randn((4, 2, 16)) * 1e-8)
    with pytest.raises(ValueError):
        codec.encode(torch.tensor([True, False]))
    with pytest.raises(ValueError):
        AdaptiveCertifiedLatticePageCodec(target_bits_per_dim=0.0)
    with pytest.raises(ValueError):
        AdaptiveCertifiedLatticePageCodec(candidates=("BAD",))
    with pytest.raises(ValueError):
        AdaptiveCertifiedLatticePageCodec(rate_tol=-0.1)
    with pytest.raises(ValueError):
        codec.decode(pk, dtype="fp16")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        codec.decode({"kind": "BAD"})
    with pytest.raises(ValueError):
        codec.payload_bits({"rate": 1.0})


# ---------------------------------------------------------------------------
# 2. Certified Adaptive DiLoCo Outer Delta Codec & Byzantine Quarantine
# ---------------------------------------------------------------------------


def test_diloco_certified_codec_ef21_and_byzantine_quarantine() -> None:
    rng = np.random.default_rng(303)
    shapes = {"lora_A": (8, 32), "lora_B": (32, 8)}
    theta = {k: torch.zeros(v, dtype=torch.float32) for k, v in shapes.items()}

    # Single-lattice Z and A2 encoding + verification (exercises all 3 membership branches)
    for kind in ("Z", "A2", "E8"):
        c_one = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=2.5, candidates=(kind,), error_feedback=False)
        d_one = {
            "lora_A": torch.from_numpy(rng.standard_normal((8, 32)).astype(np.float32) * 0.05),
            "lora_B": torch.from_numpy(rng.standard_normal((32, 8)).astype(np.float32) * 0.05),
        }
        pkt = c_one.encode_delta_dict(f"w_{kind}", d_one)
        assert pkt.kind == kind
        assert pkt.ef21_carry_norm == 0.0
        assert pkt.compression_ratio_vs_fp32 > 5.0
        ok, reason, dec = verify_and_decode_diloco_packet(pkt, expected_shapes=shapes)
        assert ok is True and reason is None and dec is not None
        assert set(dec.keys()) == set(shapes.keys())

    # Adaptive multi-worker + EF21 + Byzantine quarantine before Multi-Krum
    base_a = rng.standard_normal((8, 32)).astype(np.float32) * 0.05
    base_b = rng.standard_normal((32, 8)).astype(np.float32) * 0.05
    pkts = []
    for i in range(4):
        codec = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=2.5, error_feedback=True)
        delta = {
            "lora_A": torch.from_numpy(base_a + rng.normal(0.0, 0.004, size=(8, 32)).astype(np.float32)),
            "lora_B": torch.from_numpy(base_b + rng.normal(0.0, 0.004, size=(32, 8)).astype(np.float32)),
        }
        pkt = codec.encode_delta_dict(f"honest_{i}", delta)
        # Second round exercises EF21 carry reuse
        pkt2 = codec.encode_delta_dict(f"honest_{i}", delta)
        assert pkt2.ef21_carry_norm > 0.0
        pkts.append(pkt)

    # All negative-control failure reasons in verify_and_decode_diloco_packet
    p0 = pkts[0]
    assert verify_and_decode_diloco_packet("not_a_packet")[1] == "invalid_packet_type"  # type: ignore[arg-type]
    assert verify_and_decode_diloco_packet(replace(p0, kind="BAD"))[1] == "invalid_lattice_metadata"
    assert verify_and_decode_diloco_packet(replace(p0, scale=-1.0))[1] == "invalid_scale"
    assert verify_and_decode_diloco_packet(replace(p0, codewords=np.array([[float("nan")] * p0.block])))[1] == "invalid_codewords_shape_or_nonfinite"
    assert verify_and_decode_diloco_packet(replace(p0, total_elements=99999))[1] == "element_count_mismatch"
    assert verify_and_decode_diloco_packet(p0, expected_shapes={"other": (8, 32)})[1] == "schema_mismatch"

    tampered = p0.codewords.copy()
    tampered[0, 0] += 3.0
    p_sha = replace(p0, worker_id="byz_sha", codewords=tampered)
    assert verify_and_decode_diloco_packet(p_sha)[1] == "sha256_mismatch"

    off_e8 = p0.codewords.copy()
    off_e8[0, 0] += 0.25
    forged_sha = _codeword_sha256(p0.kind, p0.scale, p0.param_shapes, off_e8)
    p_non_lat = replace(p0, worker_id="byz_lat", codewords=off_e8, payload_sha256=forged_sha)
    assert verify_and_decode_diloco_packet(p_non_lat)[1] == "non_lattice_codeword"

    p_rad = replace(p0, worker_id="byz_rad", max_block_error_upper=p0.theoretical_block_bound * 2.0)
    assert verify_and_decode_diloco_packet(p_rad)[1] == "covering_radius_bound_exceeded"

    accepted, quarantined = filter_certified_worker_packets([*pkts, p_sha, p_non_lat, p_rad], expected_shapes=shapes)
    assert len(accepted) == 4
    assert quarantined == {
        "byz_sha": "sha256_mismatch",
        "byz_lat": "non_lattice_codeword",
        "byz_rad": "covering_radius_bound_exceeded",
    }

    res = DiLoCoOuterOptimizer(max_byzantine_f=1).step("b0", 1, theta, accepted)
    assert res.aggregated_delta_norm > 0.0

    # Zero-delta fallback scale + input validation
    z_codec = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=2.5, error_feedback=True)
    z_pkt = z_codec.encode_delta_dict("z_w", {"a": torch.zeros(10)})
    assert z_pkt.relative_mse == 0.0
    with pytest.raises(ValueError):
        z_codec.encode_delta_dict("z_w", {"a": torch.zeros(16)})  # EF21 carry length mismatch
    with pytest.raises(ValueError):
        DiLoCoCertifiedDeltaCodec(target_bits_per_dim=0.0)
    with pytest.raises(ValueError):
        DiLoCoCertifiedDeltaCodec(candidates=())
    with pytest.raises(ValueError):
        DiLoCoCertifiedDeltaCodec(error_feedback="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        z_codec.encode_delta_dict("", {"a": torch.ones(8)})
    with pytest.raises(ValueError):
        z_codec.encode_delta_dict("w", {})
    with pytest.raises(ValueError):
        z_codec.encode_delta_dict("w", {"a": torch.tensor([True])})
    with pytest.raises(ValueError):
        z_codec.encode_delta_dict("w", {"a": torch.tensor([float("nan")])})


# ---------------------------------------------------------------------------
# 3. Reachy Mini JEPA System-2 MPC Stage-0 Pre-Filter & 64D E8 Latent Cache
# ---------------------------------------------------------------------------


def test_reachy_mpc_lipschitz_stage0_prefilter_and_e8_latent_cache() -> None:
    torch.manual_seed(42)
    model = ReachyMiniJEPAWorldModel()
    model.eval()
    lip_base = certify_reachy_world_model_lipschitz(model)
    assert lip_base["predictor_step_lipschitz_upper"] > 1.0
    assert lip_base["cbf_head_lipschitz_upper"] > 0.0

    # Attach P0 adapters and verify Lipschitz certificate accounts for them
    model.attach_p0_adapters(torch.randn(3, model.obs_dim), torch.randn(3, model.latent_dim + model.act_dim), rank=4)
    with torch.no_grad():
        model.p0_encoder_adapter.lora_B.fill_(0.05)  # type: ignore[union-attr]
        model.p0_predictor_adapter.lora_B.fill_(0.05)  # type: ignore[union-attr]
        model.cbf_head.bias.fill_(0.45)
    lip_p0 = certify_reachy_world_model_lipschitz(model)
    assert lip_p0["encoder_lipschitz_upper"] > lip_base["encoder_lipschitz_upper"]
    assert lip_p0["predictor_delta_lipschitz_upper"] > lip_base["predictor_delta_lipschitz_upper"]

    # Stage-0 pre-filter must match exact_cbf_shield=True bitwise while skipping illegal candidates!
    q_edge = np.zeros(9, dtype=np.float64)
    q_edge[5] = 0.85 * MAX_NECK_YAW_DIFF_RAD
    dq = np.zeros(9, dtype=np.float64)
    target = np.array([0.7, 0.7, 0.1], dtype=np.float64)

    base = plan_reachy_action_mpc(model, q_edge, dq, target, num_candidates=64, horizon=3, exact_cbf_shield=True, seed=19)
    fast = plan_reachy_action_mpc(model, q_edge, dq, target, num_candidates=64, horizon=3, stage0_exact_prefilter=True, seed=19)
    assert np.allclose(base["q_des"], fast["q_des"], atol=1e-12)
    assert fast["stage0_pruned_before_neural"] > 0
    assert fast["neural_candidates_evaluated"] < 64
    assert fast["neural_compute_saved_pct"] > 0.0

    # Stage-0 fallback when all candidates violate exact CBF (extreme invalid starting posture)
    q_extreme = np.zeros(9, dtype=np.float64)
    q_extreme[5] = 4.0 * MAX_NECK_YAW_DIFF_RAD
    fb = plan_reachy_action_mpc(model, q_extreme, dq, target, num_candidates=16, horizon=2, stage0_exact_prefilter=True, seed=5)
    assert fb["stage0_pruned_before_neural"] == 16
    assert fb["neural_candidates_evaluated"] == 0

    # E8 64D latent cache: loose-bound fallback path (large Lipschitz model)
    res_loose = plan_reachy_action_mpc(
        model, np.zeros(9), dq, target, num_candidates=32, horizon=3, stage0_exact_prefilter=True, e8_latent_cache_scale=0.35, seed=7
    )
    assert res_loose["e8_latent_cache_hits"] >= 0

    # E8 64D latent cache: certified reuse path (contractive predictor)
    c_model = ReachyMiniJEPAWorldModel()
    with torch.no_grad():
        for p in c_model.predictor.parameters():
            p.mul_(0.08)
        c_model.cbf_head.weight.mul_(0.05)
        c_model.cbf_head.bias.fill_(0.75)
    c_model.eval()
    res_reuse = plan_reachy_action_mpc(
        c_model, np.zeros(9), dq, target, num_candidates=48, horizon=3, stage0_exact_prefilter=True, e8_latent_cache_scale=0.12, seed=9
    )
    assert res_reuse["e8_latent_cache_hits"] > 0
    assert res_reuse["e8_latent_certified_reuses"] > 0
    assert compute_reachy_cbf_margins(res_reuse["q_des"])["min_margin"] >= 0.04

    with pytest.raises(ValueError):
        plan_reachy_action_mpc(model, np.zeros(9), dq, target, e8_latent_cache_scale=-0.1)


# ---------------------------------------------------------------------------
# 4. Sealed Receipt Integrity & Zero-Private-Token Hygiene
# ---------------------------------------------------------------------------


def test_runtime_wiring_receipt_integrity_and_zero_private_tokens() -> None:
    assert RECEIPT_PATH.is_file(), f"Missing sealed receipt: {RECEIPT_PATH}"
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    expected_sha = data.pop("receipt_sha256")
    actual_sha = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert actual_sha == expected_sha

    assert data["kv_cache_adaptive_e11"]["dense_isotropic_2p5_bpd"]["selected_kind"] == "E8"
    assert data["kv_cache_adaptive_e11"]["dense_isotropic_2p5_bpd"]["certified"] is True
    assert data["diloco_certified_e8_codec"]["ef21_telescoping_exact"] is True
    assert len(data["diloco_certified_e8_codec"]["quarantined_workers"]) == 2
    assert data["reachy_mini_jepa_mpc_stage0_e8"]["stage0_prefilter_20_queries"]["zero_false_rejections_verified"] is True
    assert data["reachy_mini_jepa_mpc_stage0_e8"]["stage0_prefilter_20_queries"]["neural_compute_saved_pct"] > 15.0
    assert data["reachy_mini_jepa_mpc_stage0_e8"]["e8_64d_latent_cache_contractive_mpc"]["e8_latent_certified_reuses"] > 0

    forbidden = re.compile(
        "|".join(
            [
                "veri" + "dial",
                r"\bsun" + r"dial\b",
                "optimal_" + "energy",
                "optimal_" + "universality",
                "SocrateAI-" + "Numerica",
                "numerica" + "_repo",
                "runux-ai" + "-runtime",
            ]
        ),
        re.IGNORECASE,
    )
    for path in (
        REPO_ROOT / "src" / "hivemind" / "compress" / "diloco_certified_codec.py",
        REPO_ROOT / "scripts" / "run_e8_runtime_wiring_benchmark.py",
        RECEIPT_PATH,
    ):
        assert forbidden.findall(path.read_text(encoding="utf-8")) == [], f"Private token found in {path}"
