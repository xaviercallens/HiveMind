# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Comprehensive tests for JEPA-X^2 certified E8 routing, ker(V_0) TSV-M fusion, and DiLoCo intervals."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch

from hivemind.compress.certified_lattice_bridge import Interval
from hivemind.compress.diloco_certified_codec import DiLoCoCertifiedDeltaCodec
from hivemind.compress.diloco_interval_certifier import (
    MultiKrumIntervalCertificate,
    _higham_gamma,
    _vec_dot_interval,
    _vec_norm_interval,
    certify_diloco_multikrum_intervals,
    certify_diloco_outer_step_drift,
    certify_diloco_packet_intervals,
    certify_ef21_telescoping_envelope,
)
from hivemind.core.diloco_outer import DiLoCoOuterOptimizer, filter_byzantine_deltas_multikrum
from hivemind.jepa.jepa_leanlm_server import IndexedLean4Theorem, JepaLeanLMEngine, create_jepa_leanlm_fastapi_app
from hivemind.jepa.jepa_x2_router import (
    JEPA_X2_MODELS_SCHEMA,
    JEPA_X2_OLLAMA_TAG,
    JEPA_X2_PUBLIC_MODEL_ID,
    JEPA_X2_SCHEMA,
    JepaX2CertifiedRouter,
    _cosine_frob,
    build_jepa_x2_e8_centroid_bank,
    extract_jepa_x2_features,
    merge_jepa_x2_tsvm_nullspace,
    nearest_e8_numpy,
    route_jepa_x2_prompt,
    summarize_jepa_x2_models,
)
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = (
    REPO_ROOT
    / "artifacts"
    / "experiments"
    / "E_JEPA_X2_AND_DILOCO_INTERVAL_RECEIPT_2026-12-16.json"
)
PRIVATE_TOKEN_RE = re.compile(
    r"\b(?:veridial|sundial|optimal_energy|optimalenergyai|optimal_universality|"
    r"socrateai-numerica|numerica_repo|runux-ai-runtime)\b",
    re.IGNORECASE,
)


def _sample_delta(seed: int, scale: float = 0.2, sign: float = 1.0) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "lora_A": sign * torch.randn((8, 16), generator=g, dtype=torch.float32) * scale,
        "lora_B": sign * torch.randn((16, 8), generator=g, dtype=torch.float32) * scale,
    }


# ---------------------------------------------------------------------------
# 1. DiLoCo Outward-Rounded Interval Certification Tests
# ---------------------------------------------------------------------------


def test_higham_helpers_and_validation() -> None:
    a = np.array([1.5, -2.25, 0.75, 4.0], dtype=np.float64)
    b = np.array([-0.5, 3.0, 1.25, -1.0], dtype=np.float64)
    dot_iv = _vec_dot_interval(a, b)
    assert dot_iv.contains(float(np.dot(a, b)))
    norm_iv = _vec_norm_interval(a)
    assert norm_iv.contains(float(np.linalg.norm(a)))
    assert _vec_norm_interval(np.zeros(4)) == Interval(0.0, 0.0)

    with pytest.raises(ValueError, match="too large"):
        _higham_gamma(10**16)
    with pytest.raises(ValueError, match="matching length"):
        _vec_dot_interval(np.ones(3), np.ones(4))
    with pytest.raises(ValueError, match="non-empty"):
        _vec_norm_interval(np.array([], dtype=np.float64))


def test_certify_diloco_packet_intervals_and_rejections() -> None:
    codec = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=2.5, candidates=("E8",), error_feedback=False)
    delta = _sample_delta(101)
    pkt = codec.encode_delta_dict("w0", delta)
    shapes = {"lora_A": (8, 16), "lora_B": (16, 8)}

    cert, decoded = certify_diloco_packet_intervals(pkt, expected_shapes=shapes, reference_delta=delta)
    assert cert.valid is True
    assert decoded is not None
    assert cert.decoded_norm_interval is not None
    assert cert.true_norm_interval is not None
    assert cert.reference_enclosure_verified is True

    cert_theo, _ = certify_diloco_packet_intervals(pkt, use_theoretical_bound=True, reference_delta=delta)
    assert cert_theo.valid is True
    assert cert_theo.used_error_radius >= cert.used_error_radius
    assert cert_theo.reference_enclosure_verified is True

    # Tampered SHA-256 -> fail-closed rejection
    bad_sha = replace(pkt, payload_sha256="0" * 64)
    cert_bad, dec_bad = certify_diloco_packet_intervals(bad_sha)
    assert cert_bad.valid is False
    assert cert_bad.rejection_reason == "sha256_mismatch"
    assert dec_bad is None

    # Invalid claimed global bound (> theoretical) -> fail-closed rejection
    bad_eps = replace(pkt, global_l2_error_upper=pkt.global_l2_theoretical_bound + 1.0)
    cert_eps, dec_eps = certify_diloco_packet_intervals(bad_eps)
    assert cert_eps.valid is False
    assert cert_eps.rejection_reason == "invalid_global_error_bound"
    assert dec_eps is None

    with pytest.raises(ValueError, match="flattened length"):
        certify_diloco_packet_intervals(pkt, reference_delta={"lora_A": torch.ones((2, 2))})


def test_certify_ef21_telescoping_envelope() -> None:
    codec = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=2.5, candidates=("Z", "A2", "E8"), error_feedback=True)
    pkts = []
    trues = []
    for r in range(5):
        d = _sample_delta(200 + r, scale=0.15)
        pkts.append(codec.encode_delta_dict("worker_ef", d))
        trues.append(d)

    cert = certify_ef21_telescoping_envelope(pkts, uncompressed_deltas_over_rounds=trues)
    assert cert.rounds == 5
    assert cert.telescoping_enclosure_verified is True
    assert cert.telescoping_tightening_factor > 2.5
    assert cert.actual_cumulative_drift is not None
    assert cert.actual_cumulative_drift <= cert.final_carry_error_upper

    with pytest.raises(ValueError, match="non-empty"):
        certify_ef21_telescoping_envelope([])
    with pytest.raises(ValueError, match="same worker"):
        certify_ef21_telescoping_envelope([pkts[0], replace(pkts[1], worker_id="other")])
    with pytest.raises(ValueError, match="Invalid packet"):
        certify_ef21_telescoping_envelope([replace(pkts[0], payload_sha256="bad")])
    with pytest.raises(ValueError, match="length"):
        certify_ef21_telescoping_envelope(pkts, uncompressed_deltas_over_rounds=trues[:2])


def test_certify_diloco_multikrum_intervals_zero_flip_and_negative_control() -> None:
    g = torch.Generator(device="cpu").manual_seed(303)
    base_a = torch.randn((8, 16), generator=g) * 0.25
    base_b = torch.randn((16, 8), generator=g) * 0.25
    codec = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=2.8, candidates=("Z", "A2", "E8"), error_feedback=False)

    true_deltas: dict[str, dict[str, torch.Tensor]] = {}
    pkts = []
    for i in range(5):
        wid = f"h_{i}"
        d = {
            "lora_A": base_a + torch.randn((8, 16), generator=g) * 0.015,
            "lora_B": base_b + torch.randn((16, 8), generator=g) * 0.015,
        }
        true_deltas[wid] = d
        pkts.append(codec.encode_delta_dict(wid, d))

    d_byz = {
        "lora_A": -base_a + torch.randn((8, 16), generator=g) * 0.015,
        "lora_B": -base_b + torch.randn((16, 8), generator=g) * 0.015,
    }
    true_deltas["byz"] = d_byz
    pkts.append(codec.encode_delta_dict("byz", d_byz))

    # Forged off-E8 packet must be quarantined pre-Krum
    e8_only = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=2.5, candidates=("E8",), error_feedback=False)
    forged = e8_only.encode_delta_dict("forger", d_byz)
    bad_cw = forged.codewords.copy()
    bad_cw[0, 0] += 0.25
    pkts.append(replace(forged, codewords=bad_cw))

    mk_cert, decoded_map = certify_diloco_multikrum_intervals(pkts, max_byzantine_f=1)
    assert "forger" in mk_cert.quarantined_workers
    assert mk_cert.multikrum_selection_certified is True
    assert mk_cert.separation_margin > 0.0
    assert mk_cert.recommended_action == "accept_certified_compressed"
    assert mk_cert.rejected_workers == ("byz",)
    assert mk_cert.min_accepted_peer_cosine_lower > 0.55
    assert mk_cert.pairwise_cosine_intervals["byz|h_0"].hi < -0.5
    assert all(iv.lo >= 0.0 for iv in mk_cert.krum_score_intervals.values())

    fp32_rep = filter_byzantine_deltas_multikrum(true_deltas, max_byzantine_f=1)
    assert set(mk_cert.accepted_workers) == set(fp32_rep.accepted_workers)

    # Verify outer Nesterov step drift enclosure (both mean and trimmed_mean) against real DiLoCoOuterOptimizer!
    theta0 = {"lora_A": torch.zeros((8, 16)), "lora_B": torch.zeros((16, 8))}
    opt_exact = DiLoCoOuterOptimizer(outer_lr_eta=0.7, outer_momentum_mu=0.9, max_byzantine_f=1)
    opt_comp = DiLoCoOuterOptimizer(outer_lr_eta=0.7, outer_momentum_mu=0.9, max_byzantine_f=1)
    res_ex = opt_exact.step("b", 0, theta0, true_deltas)
    res_co = opt_comp.step("b", 0, theta0, decoded_map)
    actual_drift = float(
        torch.linalg.vector_norm(
            torch.cat([(res_ex.theta_updated[k] - res_co.theta_updated[k]).reshape(-1) for k in ("lora_A", "lora_B")])
        ).item()
    )
    drift_trim = certify_diloco_outer_step_drift(mk_cert, aggregation_mode="trimmed_mean", trimmed_mean_beta=0.2)
    drift_mean = certify_diloco_outer_step_drift(
        mk_cert, aggregation_mode="mean", prev_theta_drift_upper=0.01, prev_velocity_drift_upper=0.01
    )
    assert drift_trim.trimmed_per_side == 1
    assert actual_drift <= drift_trim.theta_drift_upper
    assert drift_mean.trimmed_per_side == 0
    assert drift_mean.theta_drift_upper > 0.01

    # Small K edge cases (K=1, K=2, f=0) & zero-norm cosine fallback
    c1, _ = certify_diloco_multikrum_intervals(pkts[:1], max_byzantine_f=1)
    assert c1.multikrum_selection_certified is True
    c2, _ = certify_diloco_multikrum_intervals(pkts[:2], max_byzantine_f=1)
    assert c2.multikrum_selection_certified is True and len(c2.pairwise_cosine_intervals) == 1
    cf0, _ = certify_diloco_multikrum_intervals(pkts[:4], max_byzantine_f=0)
    assert cf0.multikrum_selection_certified is True and cf0.rejected_workers == ()

    # Zero-norm packet tests denom_iv.lo <= 0 -> Interval(-1, 1)
    zero_pkt = e8_only.encode_delta_dict("z0", {"lora_A": torch.zeros((8, 16)), "lora_B": torch.zeros((16, 8))})
    cz, _ = certify_diloco_multikrum_intervals([zero_pkt, pkts[0]], max_byzantine_f=0)
    assert cz.pairwise_cosine_intervals["h_0|z0"] == Interval(-1.0, 1.0)

    # Negative control: coarse low-rate identical-distribution workers -> intervals overlap -> must NOT certify!
    coarse = DiLoCoCertifiedDeltaCodec(target_bits_per_dim=1.2, candidates=("E8",), error_feedback=False)
    amb_pkts = [
        coarse.encode_delta_dict(
            f"a_{i}",
            {
                "lora_A": base_a + torch.randn((8, 16), generator=g) * 0.06,
                "lora_B": base_b + torch.randn((16, 8), generator=g) * 0.06,
            },
        )
        for i in range(5)
    ]
    neg_cert, _ = certify_diloco_multikrum_intervals(amb_pkts, max_byzantine_f=1)
    assert neg_cert.multikrum_selection_certified is False
    assert neg_cert.recommended_action == "fallback_higher_rate_or_fp32"

    # Validation error branches
    with pytest.raises(ValueError, match="non-empty"):
        certify_diloco_multikrum_intervals([])
    with pytest.raises(ValueError, match="max_byzantine_f"):
        certify_diloco_multikrum_intervals(pkts[:2], max_byzantine_f=-1)
    with pytest.raises(ValueError, match="Duplicate worker_id"):
        certify_diloco_multikrum_intervals([pkts[0], pkts[0]])
    with pytest.raises(ValueError, match="quarantined"):
        certify_diloco_multikrum_intervals([replace(forged, codewords=bad_cw)])
    with pytest.raises(ValueError, match="aggregation_mode"):
        certify_diloco_outer_step_drift(mk_cert, aggregation_mode="median")
    with pytest.raises(ValueError, match="outer_lr_eta"):
        certify_diloco_outer_step_drift(mk_cert, outer_lr_eta=0.0)
    with pytest.raises(ValueError, match="outer_momentum_mu"):
        certify_diloco_outer_step_drift(mk_cert, outer_momentum_mu=1.0)
    with pytest.raises(ValueError, match="non-negative"):
        certify_diloco_outer_step_drift(mk_cert, prev_theta_drift_upper=-0.1)
    with pytest.raises(ValueError, match="trimmed_mean_beta"):
        certify_diloco_outer_step_drift(mk_cert, trimmed_mean_beta=0.5)
    empty_mk = replace(mk_cert, accepted_workers=())
    with pytest.raises(ValueError, match="no accepted workers"):
        certify_diloco_outer_step_drift(empty_mk)
    # trim_k guard when 2 * trim_k >= K (edge check)
    two_mk = replace(mk_cert, accepted_workers=mk_cert.accepted_workers[:2])
    c_two = certify_diloco_outer_step_drift(two_mk, aggregation_mode="trimmed_mean")
    assert c_two.trimmed_per_side == 0


# ---------------------------------------------------------------------------
# 2. JEPA-X^2 Certified E8 Routing & ker(V_0) TSV-M Fusion Tests
# ---------------------------------------------------------------------------


def test_jepa_x2_features_e8_bank_and_validation() -> None:
    v_fr = extract_jepa_x2_features("Prouver un théorème formel en Lean 4")
    assert v_fr.shape == (128,)
    assert abs(float(np.linalg.norm(v_fr)) - 1.0) < 1e-12
    assert float(np.linalg.norm(extract_jepa_x2_features("   les des   "))) == 0.0

    with pytest.raises(TypeError, match="str"):
        extract_jepa_x2_features(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="multiple of 8"):
        extract_jepa_x2_features("lean4", dim=18)
    with pytest.raises(ValueError, match="Expected shape"):
        nearest_e8_numpy(np.zeros((2, 6)))

    bank = build_jepa_x2_e8_centroid_bank(dim=128)
    assert len(bank.adapter_ids) == len(JEPA_X_SPECIALIST_REGISTRY) == 11
    assert bank.ram_compression_ratio > 7.0
    assert float(np.max(bank.error_radii)) < 0.035

    with pytest.raises(ValueError, match="e8_scale"):
        build_jepa_x2_e8_centroid_bank(e8_scale=0.0)
    with pytest.raises(ValueError, match="too small for int8"):
        build_jepa_x2_e8_centroid_bank(e8_scale=1e-5)


def test_jepa_x2_certified_router_zero_misroutes_and_fallback() -> None:
    router = JepaX2CertifiedRouter()

    # Constructor guards
    with pytest.raises(ValueError, match="keyword_bonus_weight"):
        JepaX2CertifiedRouter(keyword_bonus_weight=2.0)
    with pytest.raises(ValueError, match="min_activation_score"):
        JepaX2CertifiedRouter(min_activation_score=0.5, cross_domain_min_score=0.3)
    with pytest.raises(ValueError, match="cross_domain_ratio"):
        JepaX2CertifiedRouter(cross_domain_ratio=0.0)
    with pytest.raises(TypeError, match="string"):
        router.route_prompt_certified(None)  # type: ignore[arg-type]

    # Explicit specialist selection
    exp = router.route_prompt_certified("anything", requested_model="hivemind/jepa-rustlm-v2", prefer_edge_15b=True)
    assert exp.mode == "explicit_specialist"
    assert exp.primary_adapter_id == "rust_verus_p0"
    assert exp.recommended_scale == "1.5b"
    assert exp.certified_directly_from_e8 is True

    # Single specialist (EN + FR), cross-domain Sparse Top-2 TSV-M, and OOD fallback
    cases = [
        ("Prove theorem tadpole_conservation in Lean 4 Mathlib using omega without sorry", "single_specialist", "lean4_prover_p0"),
        ("Demontrer un theoreme par verification formelle avec tactique et axiome sans erreur", "single_specialist", "lean4_prover_p0"),
        ("Corriger une fuite memoire sur pointeur libere avec ASan et debordement tampon", "single_specialist", "seclm_asan_patcher_p0"),
        ("Prove Lean 4 theorem with omega Mathlib and verify Rust Verus vstd ensures requires borrow checker", "sparse_topk_tsvm_k2", "lean4_prover_p0"),
        ("Bonjour, quelle est la meteo aujourd hui a Paris ?", "fallback_swarm", "jepa_x_6way_swarm_fused_p0"),
    ]
    for prompt, exp_mode, exp_primary in cases:
        dec = router.route_prompt_certified(prompt)
        exact_scores, _, _ = router._compute_scores(prompt, use_exact=True)
        ex_mode, ex_primary, ex_weights, _ = router._decide_from_scores(exact_scores, allow_tsvm_fusion=True)
        assert dec.mode == ex_mode == exp_mode
        assert dec.primary_adapter_id == ex_primary
        assert set(dec.adapter_weights.keys()) == set(ex_weights.keys())
        if exp_mode != "sparse_topk_tsvm_k2":
            assert dec.primary_adapter_id == exp_primary
        d = dec.to_dict()
        assert d["schema"] == JEPA_X2_SCHEMA
        assert prompt not in json.dumps(d)

    # Single-specialist mode with allow_tsvm_fusion=False
    no_fuse = router.route_prompt_certified(
        "Prove Lean 4 theorem with omega Mathlib and verify Rust Verus vstd ensures requires borrow checker",
        allow_tsvm_fusion=False,
    )
    assert no_fuse.mode == "single_specialist"

    # Coarse E8 scale forces exact FP64 fallback on overlapping intervals with ZERO misroutes
    coarse_router = JepaX2CertifiedRouter(e8_scale=0.16)
    fallback_triggered = 0
    for prompt in (
        "Audit CVE vulnerability triage and patch buffer overflow ASan CWE-787",
        "Prove Lean 4 theorem with omega and score epistemic trap false lemma rerank",
        "Prove Lean 4 theorem with omega Mathlib and verify Rust Verus vstd ensures requires borrow checker",
        "Bonjour, quelle est la meteo aujourd hui a Paris ?",
    ):
        dec = coarse_router.route_prompt_certified(prompt)
        ex_sc, _, _ = coarse_router._compute_scores(prompt, use_exact=True)
        ex_mode, ex_primary, ex_w, _ = coarse_router._decide_from_scores(ex_sc, allow_tsvm_fusion=True)
        assert dec.mode == ex_mode
        assert dec.primary_adapter_id == ex_primary
        assert set(dec.adapter_weights.keys()) == set(ex_w.keys())
        if dec.used_exact_fallback:
            fallback_triggered += 1
    assert fallback_triggered >= 1

    # Convenience functions
    route_d = route_jepa_x2_prompt("Verify Rust Verus vstd ensures requires borrow checker")
    assert route_d["primary_adapter_id"] == "rust_verus_p0"
    summary = summarize_jepa_x2_models()
    assert summary["schema"] == JEPA_X2_MODELS_SCHEMA
    assert summary["specialist_count"] == 11
    assert summary["gpu_vram_mib"] == 0


def test_merge_jepa_x2_tsvm_nullspace_and_validation() -> None:
    rng = np.random.default_rng(777)
    d_out, d_in, r_prose = 32, 64, 8
    q_v0, _ = np.linalg.qr(rng.standard_normal((d_in, r_prose)))
    v0 = q_v0.T

    bank = {
        aid: (rng.standard_normal((d_out, 4)) @ rng.standard_normal((4, d_in))) / 8.0
        for aid in JEPA_X_SPECIALIST_REGISTRY.keys()
    }
    cert_e8 = merge_jepa_x2_tsvm_nullspace(
        adapter_deltas=bank,
        adapter_weights={"lean4_prover_p0": 0.6, "rust_verus_p0": 0.4},
        v0_basis=v0,
        max_rank_per_adapter=4,
        compress_e8=True,
        e8_scale=0.02,
        all_bank_deltas=bank,
    )
    assert cert_e8.prose_annihilation_frobenius < 1e-11
    assert cert_e8.post_e8_prose_annihilation_frobenius < 1e-11
    assert cert_e8.tsvm_gain_over_uniform_bank is not None and cert_e8.tsvm_gain_over_uniform_bank > 0.15
    assert cert_e8.e8_compressed is True and cert_e8.e8_frobenius_error_upper > 0.0

    cert_raw = merge_jepa_x2_tsvm_nullspace(
        adapter_deltas=bank,
        adapter_weights={"lean4_prover_p0": 1.0},
        v0_basis=v0,
        compress_e8=False,
    )
    assert cert_raw.e8_compressed is False
    assert cert_raw.e8_frobenius_error_upper == 0.0
    assert cert_raw.prose_annihilation_frobenius < 1e-11
    assert _cosine_frob(np.zeros((2, 2)), np.ones((2, 2))) == 0.0

    with pytest.raises(ValueError, match="non-empty"):
        merge_jepa_x2_tsvm_nullspace(bank, {}, v0)
    with pytest.raises(ValueError, match="positive weight"):
        merge_jepa_x2_tsvm_nullspace(bank, {"lean4_prover_p0": 0.0}, v0)
    with pytest.raises(ValueError, match="max_rank_per_adapter"):
        merge_jepa_x2_tsvm_nullspace(bank, {"lean4_prover_p0": 1.0}, v0, max_rank_per_adapter=0)
    with pytest.raises(ValueError, match="e8_scale"):
        merge_jepa_x2_tsvm_nullspace(bank, {"lean4_prover_p0": 1.0}, v0, e8_scale=0.0)
    with pytest.raises(KeyError, match="Missing delta"):
        merge_jepa_x2_tsvm_nullspace(bank, {"missing_id": 1.0}, v0)
    with pytest.raises(ValueError, match="rows < cols"):
        merge_jepa_x2_tsvm_nullspace(bank, {"lean4_prover_p0": 1.0}, np.eye(d_in))
    with pytest.raises(ValueError, match="shape"):
        merge_jepa_x2_tsvm_nullspace({"lean4_prover_p0": np.zeros((4, 8))}, {"lean4_prover_p0": 1.0}, v0)
    with pytest.raises(ValueError, match="same d_out"):
        merge_jepa_x2_tsvm_nullspace(
            {"a": np.zeros((4, d_in)), "b": np.zeros((6, d_in))},
            {"a": 0.5, "b": 0.5},
            v0,
        )


def test_fastapi_v2_jepa_x2_endpoints() -> None:
    dummy_thm = IndexedLean4Theorem(
        item_id="t0",
        source="hivemind_spec",
        file_path="lean4/HiveMindSpec.lean",
        theorem_signature="theorem demo_true : True",
        proof_term=":= by trivial",
        identifiers=frozenset({"demo_true"}),
    )
    engine = JepaLeanLMEngine(indexed_theorems=[dummy_thm])
    app = create_jepa_leanlm_fastapi_app(engine=engine)
    client = TestClient(app)

    models_resp = client.get("/v1/models")
    assert models_resp.status_code == 200
    assert any(m["id"] == JEPA_X2_PUBLIC_MODEL_ID for m in models_resp.json()["data"])

    tags_resp = client.get("/api/tags")
    assert tags_resp.status_code == 200
    assert any(m["name"] == JEPA_X2_OLLAMA_TAG for m in tags_resp.json()["models"])

    x2_models = client.get("/v2/jepa-x2/models")
    assert x2_models.status_code == 200
    body_m = x2_models.json()
    assert body_m["schema"] == JEPA_X2_MODELS_SCHEMA
    assert body_m["specialist_count"] == 11

    x2_single = client.post(
        "/v2/jepa-x2/route",
        json={"prompt": "Prove theorem tadpole_conservation in Lean 4 Mathlib using omega without sorry"},
    )
    assert x2_single.status_code == 200
    body_s = x2_single.json()
    assert body_s["schema"] == JEPA_X2_SCHEMA
    assert body_s["mode"] == "single_specialist"
    assert body_s["primary_adapter_id"] == "lean4_prover_p0"
    assert body_s["certified_directly_from_e8"] is True

    x2_route = client.post(
        "/v2/jepa-x2/route",
        json={"prompt": "Prove Lean 4 theorem with omega linarith Mathlib without sorry and verify Rust Verus vstd"},
    )
    assert x2_route.status_code == 200
    body_r = x2_route.json()
    assert body_r["schema"] == JEPA_X2_SCHEMA
    assert body_r["mode"] == "sparse_topk_tsvm_k2"
    assert len(body_r["adapter_weights"]) == 2
    assert body_r["certified_directly_from_e8"] is True


def test_sealed_receipt_integrity_and_zero_private_tokens() -> None:
    assert RECEIPT_PATH.is_file(), f"Missing receipt: {RECEIPT_PATH}"
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert data["schema"] == "hivemind.jepa_x2_and_diloco_interval_receipt.v1"

    recorded = data["receipt_sha256"]
    without = {k: v for k, v in data.items() if k != "receipt_sha256"}
    canonical = json.dumps(without, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == recorded

    diloco = data["diloco_interval_certification"]
    assert diloco["multikrum_survivor_flips_vs_fp32"] == 0
    assert diloco["outer_step_drift_violations"] == 0
    assert diloco["ef21_5round_telescoping"]["enclosure_verified"] is True
    assert diloco["negative_control_ambiguous_boundary"]["multikrum_selection_certified"] is False

    x2 = data["jepa_x2_certified_routing_and_tsvm"]
    assert x2["zero_misroutes_vs_fp64"] is True
    assert x2["tsvm_ker_v0_merge_benchmark"]["post_e8_prose_annihilation_frobenius"] < 1e-11
    assert x2["tsvm_ker_v0_merge_benchmark"]["tsvm_gain_over_uniform_11way"] > 0.1

    for rel_path in (
        "src/hivemind/compress/diloco_interval_certifier.py",
        "src/hivemind/jepa/jepa_x2_router.py",
        "scripts/run_jepa_x2_and_diloco_interval_benchmark.py",
        "artifacts/experiments/E_JEPA_X2_AND_DILOCO_INTERVAL_RECEIPT_2026-12-16.json",
    ):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert PRIVATE_TOKEN_RE.search(text) is None, f"Private token leaked in {rel_path}"
