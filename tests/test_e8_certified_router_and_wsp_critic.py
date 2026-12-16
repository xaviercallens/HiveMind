# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Comprehensive tests for E8-certified Semantic Alveole Routing and JEPA-WSP Critic surprise intervals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import pytest
import torch

from hivemind.jepa.latent_jepa_wsp_critic import (
    build_frozen_jepa_predictor,
    evaluate_jepa_surprise_e8_certified,
    fit_frozen_jepa_predictor_closed_form,
)
from hivemind.jepa.semantic_alveole_router import (
    DEFAULT_ALVEOLE_DOMAINS,
    SemanticAlveoleRouterConfig,
    fit_paired_view_jepa_router_from_prompts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = (
    REPO_ROOT / "artifacts" / "experiments" / "E_E8_ROUTER_AND_WSP_CRITIC_RECEIPT_2026-12-15.json"
)


def test_semantic_alveole_router_e8_certified_zero_misroutes_and_escalation() -> None:
    train_pairs = [
        ("Write a FastAPI Python endpoint with pytest unit tests", "code_python"),
        ("Compute matrix eigenvalue spectrum and Fourier integral", "math_reasoning"),
        ("Simulate symplectic Navier-Stokes Hamiltonian Kepler orbit", "physics_sim"),
        ("Implement zero-copy Rust cargo crate with tokio lifetimes", "systems_rust"),
        ("Audit SQL injection XSS SSRF CVE exploit payload with TLS", "cyber_sec"),
        ("Analyze CRISPR Cas9 genome protein folding and RNA sequence", "bio_med"),
        ("Prove Lean 4 Mathlib theorem with omega tactic zero sorry", "formal_lean4"),
        ("Hello how are you doing today what is the weather", "general_chat"),
    ]
    cfg = SemanticAlveoleRouterConfig(
        feature_dim=256,
        temperature=0.20,
        min_cosine_similarity=0.18,
        min_top2_margin=0.02,
    )
    router = fit_paired_view_jepa_router_from_prompts(
        [p for p, _ in train_pairs],
        [d for _, d in train_pairs],
        alveole_names=DEFAULT_ALVEOLE_DOMAINS,
        config=cfg,
    )
    lip = router.certify_router_lipschitz()
    assert lip["prompt_proj_spectral_norm_upper"] > 0.0
    assert lip["normalized_entropy_cosine_lipschitz_upper"] >= 10.0

    # High-margin in-domain prompt -> certified directly from E8 with exact parity
    p_code = "Write a FastAPI Python endpoint with pytest unit tests"
    ref = router.route_prompt(p_code)
    e8_ok = router.route_prompt_e8_certified(p_code, scale=0.0005)
    assert e8_ok["certified_from_e8"] is True
    assert e8_ok["escalated_to_exact"] is False
    assert e8_ok["receipt"].selected_alveole == ref.selected_alveole
    assert e8_ok["receipt"].fallback_triggered == ref.fallback_triggered

    # Coarse scale -> bound widens, escalates safely to exact without misrouting!
    e8_coarse = router.route_prompt_e8_certified(p_code, scale=0.05)
    assert e8_coarse["escalated_to_exact"] is True
    assert e8_coarse["receipt"].selected_alveole == ref.selected_alveole

    # Zero-norm prompt (empty whitespace) -> escalates safely on zero-norm branch
    e8_zero = router.route_prompt_e8_certified("   ", scale=0.001)
    assert e8_zero["escalated_to_exact"] is True
    assert e8_zero["receipt"].fallback_triggered is True

    # Validation checks
    with pytest.raises(ValueError):
        router.route_features_e8_certified(torch.zeros(256, dtype=torch.float64), scale=0.0)
    with pytest.raises(ValueError):
        router.route_features_e8_certified(torch.zeros(16, dtype=torch.float64), scale=0.01)
    with pytest.raises(TypeError):
        router.route_prompt_e8_certified(123)  # type: ignore[arg-type]


def test_wsp_critic_lipschitz_and_e8_surprise_enclosure_all_modes() -> None:
    gen = torch.Generator(device="cpu").manual_seed(99)
    # Test both exact multiple-of-8 (64D) and non-multiple-of-8 (10D -> exercises padding!)
    for d in (64, 10):
        z_ctx = torch.randn(24, d, generator=gen, dtype=torch.float64) * 0.3
        z_tgt = torch.randn(24, d, generator=gen, dtype=torch.float64) * 0.3
        for mode, act, res in (
            ("linear", "gelu", False),
            ("linear", "gelu", True),
            ("mlp", "gelu", False),
            ("mlp", "silu", True),
            ("mlp", "tanh", False),
        ):
            pred = build_frozen_jepa_predictor(d, d, mode=mode, activation=act, residual=res, seed=7)
            lip = pred.certify_lipschitz_upper()
            assert lip > (1.0 if res else 0.0)
            ev = evaluate_jepa_surprise_e8_certified(pred, z_ctx, z_tgt, scale=0.03)
            assert ev["certified_enclosure"] is True
            assert ev["e_jepa_interval_lo"] <= ev["e_jepa_exact"] <= ev["e_jepa_interval_hi"]
            assert ev["compression_ratio_vs_fp32"] > 2.0

    # Fitted closed-form predictor separates good vs bad candidate from E8 alone
    z_c = torch.randn(32, 32, generator=gen, dtype=torch.float64) * 0.3
    w = torch.randn(32, 32, generator=gen, dtype=torch.float64) * 0.1
    z_good = z_c @ w.T + torch.randn(32, 32, generator=gen, dtype=torch.float64) * 0.02
    z_bad = z_c @ w.T + torch.randn(32, 32, generator=gen, dtype=torch.float64) * 0.40
    pred_fit = fit_frozen_jepa_predictor_closed_form(z_c, z_good, mode="linear", ridge_lambda=0.1)
    ev_g = evaluate_jepa_surprise_e8_certified(pred_fit, z_c, z_good, scale=0.02)
    ev_b = evaluate_jepa_surprise_e8_certified(pred_fit, z_c, z_bad, scale=0.02)
    assert ev_g["e_jepa_interval_hi"] < ev_b["e_jepa_interval_lo"]

    # Error handling
    with pytest.raises(TypeError):
        evaluate_jepa_surprise_e8_certified("bad", z_c, z_good)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_jepa_surprise_e8_certified(pred_fit, z_c, z_good, scale=-0.1)
    with pytest.raises(ValueError):
        evaluate_jepa_surprise_e8_certified(pred_fit, z_c[:4], z_good[:6], scale=0.02)
    with pytest.raises(ValueError):
        evaluate_jepa_surprise_e8_certified(pred_fit, torch.zeros((4, 16), dtype=torch.float64), z_good[:4], scale=0.02)


def test_router_wsp_receipt_integrity_and_zero_private_tokens() -> None:
    assert RECEIPT_PATH.is_file(), f"Missing sealed receipt: {RECEIPT_PATH}"
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    expected_sha = data.pop("receipt_sha256")
    actual_sha = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert actual_sha == expected_sha

    r = data["semantic_alveole_router_e8"]
    assert r["zero_misroutes_verified"] is True
    assert r["certified_direct_fraction"] >= 0.7
    for mode in ("linear", "mlp"):
        w = data["latent_jepa_wsp_critic_e8"][mode]
        assert w["good_enclosed"] is True
        assert w["bad_enclosed"] is True
        assert w["good_vs_bad_strictly_separated_from_e8"] is True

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
        REPO_ROOT / "scripts" / "run_e8_router_and_wsp_critic_benchmark.py",
        RECEIPT_PATH,
    ):
        assert forbidden.findall(path.read_text(encoding="utf-8")) == [], f"Private token found in {path}"
