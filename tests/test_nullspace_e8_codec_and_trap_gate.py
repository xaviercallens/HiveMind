# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Comprehensive tests for isometric ker(V_0) E8 LoRA compression and certified zero-flip E8 Trap Gate."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pytest
import torch

from hivemind.jepa.nullspace_e8_codec import (
    CertifiedE8EmbeddingTrapGate,
    _packet_sha256,
    build_nullspace_isometric_basis,
    compress_p0_lora_in_nullspace,
    decode_and_verify_p0_adapter_packet,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = (
    REPO_ROOT / "artifacts" / "experiments" / "E_NULLSPACE_E8_AND_TRAP_GATE_RECEIPT_2026-12-15.json"
)


def test_isometric_nullspace_basis_and_p0_e8_compression_and_verification() -> None:
    torch.manual_seed(17)
    v0 = torch.randn(8, 32, dtype=torch.float64)
    v0_ortho, u_perp = build_nullspace_isometric_basis(v0)
    assert v0_ortho.shape == (8, 32)
    assert u_perp.shape == (32, 24)
    assert float(torch.linalg.matrix_norm(v0_ortho @ u_perp, ord="fro").item()) < 1e-13
    assert float(torch.linalg.matrix_norm(u_perp.T @ u_perp - torch.eye(24, dtype=torch.float64), ord="fro").item()) < 1e-13

    lora_b = torch.randn(32, 4, dtype=torch.float64) * 0.3
    lora_a = torch.randn(4, 32, dtype=torch.float64) * 0.4

    # Exercise E8, Z, and A2 + explicit scale and auto-calibrated scale + non-multiple-of-8 padding
    for kind in ("E8", "Z", "A2"):
        pkt, a_hat, diag = compress_p0_lora_in_nullspace(lora_b, lora_a, v0, lora_scale=1.5, kind=kind, scale=0.12)
        assert pkt.kind == kind
        assert pkt.compression_ratio_vs_ambient_fp32 > 4.0
        assert diag["isometry_discrepancy"] < 1e-12
        assert diag["annihilation_norm_isometric_e8"] < 1e-12
        assert diag["annihilation_norm_naive_ambient_e8"] > 1e-4
        assert diag["delta_w_actual_fro_error"] <= diag["delta_w_certified_fro_error_upper"]
        ok, reason, a_dec = decode_and_verify_p0_adapter_packet(pkt, u_perp, v0_ortho)
        assert ok is True and reason is None and a_dec is not None
        assert torch.allclose(a_hat, a_dec, atol=1e-12)

    # Auto-calibrated rate mode + zero-LoRA fallback scale
    pkt_auto, _, _ = compress_p0_lora_in_nullspace(lora_b, lora_a, v0, kind="E8", target_bits_per_dim=2.5)
    assert pkt_auto.annihilation_norm_after_decode < 1e-12
    pkt_zero, _, _ = compress_p0_lora_in_nullspace(lora_b, torch.zeros_like(lora_a), v0, kind="E8", target_bits_per_dim=2.5)
    assert pkt_zero.certified_a_fro_error_upper < 1e-300

    # Fail-closed verification negative controls
    assert decode_and_verify_p0_adapter_packet("bad", u_perp, v0_ortho)[1] == "invalid_packet_type"  # type: ignore[arg-type]
    assert decode_and_verify_p0_adapter_packet(replace(pkt_auto, kind="BAD"), u_perp, v0_ortho)[1] == "invalid_lattice_metadata"
    assert decode_and_verify_p0_adapter_packet(replace(pkt_auto, scale=0.0), u_perp, v0_ortho)[1] == "invalid_scale"
    assert decode_and_verify_p0_adapter_packet(
        replace(pkt_auto, codewords_a_null=np.array([[float("nan")] * 8])), u_perp, v0_ortho
    )[1] == "invalid_codewords"
    assert decode_and_verify_p0_adapter_packet(pkt_auto, u_perp[:, :4], v0_ortho)[1] == "nullspace_basis_shape_mismatch"
    assert decode_and_verify_p0_adapter_packet(
        replace(pkt_auto, codewords_a_null=np.zeros((1, 8))), u_perp, v0_ortho
    )[1] == "codeword_count_too_small"

    bad_cw = pkt_auto.codewords_a_null.copy()
    bad_cw[0, 0] += 0.25
    assert decode_and_verify_p0_adapter_packet(replace(pkt_auto, codewords_a_null=bad_cw), u_perp, v0_ortho)[1] == "sha256_mismatch"

    forged_sha = _packet_sha256(
        pkt_auto.kind, pkt_auto.scale, pkt_auto.lora_b_shape, pkt_auto.lora_a_shape, pkt_auto.nullspace_dim, bad_cw
    )
    assert decode_and_verify_p0_adapter_packet(
        replace(pkt_auto, codewords_a_null=bad_cw, payload_sha256=forged_sha), u_perp, v0_ortho
    )[1] == "non_lattice_codeword"

    # Violated annihilation check when wrong non-orthogonal v0_ortho is passed
    assert decode_and_verify_p0_adapter_packet(pkt_auto, u_perp, u_perp.T)[1] == "nullspace_annihilation_violated"

    # Input validation
    with pytest.raises(ValueError):
        build_nullspace_isometric_basis(torch.zeros(16))
    with pytest.raises(ValueError):
        build_nullspace_isometric_basis(torch.tensor([[float("nan"), 1.0]]))
    with pytest.raises(ValueError):
        build_nullspace_isometric_basis(torch.eye(8, dtype=torch.float64))  # full rank -> trivial ker(V_0)
    with pytest.raises(KeyError):
        compress_p0_lora_in_nullspace(lora_b, lora_a, v0, kind="BAD")
    with pytest.raises(ValueError):
        compress_p0_lora_in_nullspace(lora_b, lora_a, v0, lora_scale=float("nan"))
    with pytest.raises(ValueError):
        compress_p0_lora_in_nullspace(torch.zeros(4), lora_a, v0)
    with pytest.raises(ValueError):
        compress_p0_lora_in_nullspace(torch.full((32, 4), float("nan")), lora_a, v0)
    with pytest.raises(ValueError):
        compress_p0_lora_in_nullspace(torch.randn(32, 6, dtype=torch.float64), lora_a, v0)
    with pytest.raises(ValueError):
        compress_p0_lora_in_nullspace(lora_b, torch.randn(4, 16, dtype=torch.float64), v0)
    with pytest.raises(ValueError):
        compress_p0_lora_in_nullspace(lora_b, lora_a, v0, scale=-0.1)


def test_certified_e8_embedding_trap_gate_zero_flips_and_negative_control() -> None:
    rng = np.random.default_rng(55)
    dim = 64
    w = rng.standard_normal(dim)
    w = w / np.linalg.norm(w)
    z = rng.normal(0.0, 0.3, size=(400, dim))
    labels = np.where(np.arange(400) < 200, 1.0, -1.0)
    z = z + (rng.uniform(0.02, 1.4, size=400) * labels)[:, None] * w[None, :]

    gate = CertifiedE8EmbeddingTrapGate(w, bias=0.0, threshold=0.0, scale=0.10)
    aud_pv = gate.audit_compressed_classification(z, use_universal_covering_bound=False, eps_divisor=1.0)
    assert aud_pv.zero_flips_verified is True
    assert aud_pv.false_verdict_flips == 0
    assert aud_pv.certified_decision_fraction > 0.65
    assert aud_pv.compression_ratio_vs_fp32 > 6.0

    aud_uv = gate.audit_compressed_classification(z, use_universal_covering_bound=True, eps_divisor=1.0)
    assert aud_uv.zero_flips_verified is True
    assert aud_uv.false_verdict_flips == 0

    # Negative control: drastically underestimated eps triggers false verdict flips!
    aud_neg = gate.audit_compressed_classification(z, use_universal_covering_bound=False, eps_divisor=100.0)
    assert aud_neg.false_verdict_flips > 0
    assert aud_neg.zero_flips_verified is False

    # Validation checks
    with pytest.raises(ValueError):
        CertifiedE8EmbeddingTrapGate(np.ones(10), 0.0)
    with pytest.raises(ValueError):
        CertifiedE8EmbeddingTrapGate(w, float("nan"))
    with pytest.raises(ValueError):
        CertifiedE8EmbeddingTrapGate(w, 0.0, threshold=float("inf"))
    with pytest.raises(ValueError):
        CertifiedE8EmbeddingTrapGate(w, 0.0, scale=0.0)
    with pytest.raises(ValueError):
        gate.compress_embeddings_e8(np.ones((4, 32)))
    with pytest.raises(ValueError):
        gate.audit_compressed_classification(z, eps_divisor=0.0)


def test_nullspace_e8_receipt_integrity_and_zero_private_tokens() -> None:
    assert RECEIPT_PATH.is_file(), f"Missing sealed receipt: {RECEIPT_PATH}"
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    expected_sha = data.pop("receipt_sha256")
    actual_sha = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert actual_sha == expected_sha

    iso = data["isometric_nullspace_e8_lora"]
    assert iso["zero_prose_leakage_verified"] is True
    assert iso["delta_w_bound_holds"] is True
    assert iso["rankme_preservation_ratio"] > 0.98
    assert all(iso["negative_controls"].values())

    tg = data["certified_e8_embedding_trap_gate"]
    assert tg["per_vector_certified"]["zero_flips_verified"] is True
    assert tg["universal_e8_bound_certified"]["zero_flips_verified"] is True
    assert tg["negative_control_eps_div_20"]["control_detected_flips"] is True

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
        REPO_ROOT / "src" / "hivemind" / "jepa" / "nullspace_e8_codec.py",
        REPO_ROOT / "scripts" / "run_nullspace_e8_and_trap_gate_benchmark.py",
        RECEIPT_PATH,
    ):
        assert forbidden.findall(path.read_text(encoding="utf-8")) == [], f"Private token found in {path}"
