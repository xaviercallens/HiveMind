# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Deterministic CPU evaluation of E8 / Leech lattice quantization & KLT/Hadamard codecs for NemoChonk-Nano/Light.

Evaluates mathematically (zero GPU, zero torch, zero network) whether HiveMind's lattice codecs
(`hivemind.compress.lattice_quantizer`, `hivemind.compress.kv_lattice`, `hivemind.compress.certified_lattice_bridge`,
Zenodo `10.5281/zenodo.23295142`) and KLT/Hadamard incoherence rotation + Gosset E8 / hexagonal A2
quantization + certified factorised rate accounting can compress `NemoChonk-Nano-95B-A7B-Preview` — or a
domain-pruned scientific `NemoChonk-Nano-Light` variant — into HiveMind's target envelopes:
  - GCP Spot Tesla T4 (`11.06 GiB` usable VRAM under the `4,300 MiB` AGENTS.md floor)
  - Local Desktop RTX 2070 (8 GB VRAM) + 32 GiB RAM
  - macOS Apple Silicon 32 GiB Unified Memory (default `21.33 GiB` Metal limit)
  - Single 24 GB GPU (RTX 3090 / 4090) & 32 GB GPU (RTX 5090)

Explicitly separates proven lattice NSM constants (Conway & Sloane / HiveMind lattice decoders) from
unmeasured engineering hypotheses (in-domain MoE expert pruning quality, fused GPU E8P/Leech kernels).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

from hivemind.jepa.gwaya_jepa_x2_bridge import T4_MIN_FREE_VRAM_MIB
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY
from hivemind.jepa.mistral5_feasibility import (
    EXPECTED_SPECIALIST_COUNT,
    HIVEMIND_HARDWARE_PROFILES,
    NEMO_CHONK_NANO_95B,
    compute_kv_and_state_mib,
)

MISTRAL5_LATTICE_EVAL_SCHEMA: str = "hivemind.mistral5_nemochonk.e8_leech_lattice_eval.v1"

# Verified text-only parameter split of NemoChonk-Nano-95B-A7B-Preview (without 3.11 GiB Vision & 3.53 GiB MTP)
NANO_TEXT_DENSE_PARAMS_B: float = 4.5
NANO_ROUTED_MOE_PARAMS_B: float = 85.0
NANO_TOTAL_EXPERTS: int = 512
NANO_LATENT_MOE_DIM: int = 768

# Exact / Tier-L literature Normalized Second Moments G(Lambda) matching lattice_quantizer.py & certified_lattice_bridge.py
G_Z: float = 1.0 / 12.0
G_A2: float = 5.0 / (36.0 * math.sqrt(3.0))
G_E8: float = 929.0 / 12960.0
G_LEECH_TIER_L: float = 0.065771  # Conway & Sloane SPLAG (Tier L literature constant)
G_SPHERE_LIMIT: float = 1.0 / (2.0 * math.pi * math.e)


@dataclass(frozen=True)
class LatticeSpec:
    """Verified geometric & engineering properties of a quantization lattice in HiveMind."""

    name: str
    dimension: int
    nsm: float
    kissing_number: int
    decoder_implemented_in_hivemind: bool
    fused_inference_kernel_ready: bool
    recommended_role: str


LATTICE_SPECS: dict[str, LatticeSpec] = {
    "Z": LatticeSpec(
        name="Z",
        dimension=1,
        nsm=G_Z,
        kissing_number=2,
        decoder_implemented_in_hivemind=True,
        fused_inference_kernel_ready=True,
        recommended_role="Scalar quantization baseline (standard GGUF Q4/Q2 without lattice shaping).",
    ),
    "A2": LatticeSpec(
        name="A2",
        dimension=2,
        nsm=G_A2,
        kissing_number=6,
        decoder_implemented_in_hivemind=True,
        fused_inference_kernel_ready=False,
        recommended_role="Zero-transform 2D RoPE KV-cache quantization (H1.6 hexagonal plane, +0.167 dB over Z2).",
    ),
    "E8": LatticeSpec(
        name="E8",
        dimension=8,
        nsm=G_E8,
        kissing_number=240,
        decoder_implemented_in_hivemind=True,
        fused_inference_kernel_ready=False,
        recommended_role=(
            "Best performance-per-dB lattice for 2.0-3.0 bpw MoE weights (with KLT/Hadamard incoherence "
            "rotation) and E11 KV pages: 2^16 SRAM LUT decodable, 0 mismatches in 3e6 brute-force checks."
        ),
    ),
    "Leech": LatticeSpec(
        name="Leech",
        dimension=24,
        nsm=G_LEECH_TIER_L,
        kissing_number=196_560,
        decoder_implemented_in_hivemind=False,
        fused_inference_kernel_ready=False,
        recommended_role=(
            "Ultra-low-rate (1.0-1.5 bpw) offline MoE compression & cold expert archival via Golay G24/Turyn "
            "shells (+0.374 dB over E8, 196,560 minimal vectors); needs new Golay decoder + GPU kernel first."
        ),
    ),
}


def compute_lattice_shaping_metrics() -> dict[str, dict[str, Any]]:
    """Compute exact Zador high-rate MSE reduction, SNR gain (dB), and rate saving (bits/dim) vs scalar Z."""
    out: dict[str, dict[str, Any]] = {}
    for key, spec in LATTICE_SPECS.items():
        mse_reduction_pct = 100.0 * (1.0 - (spec.nsm / G_Z))
        snr_gain_db = 10.0 * math.log10(G_Z / spec.nsm)
        rate_saving_bpd = 0.5 * math.log2(G_Z / spec.nsm)
        gap_to_sphere_db = 10.0 * math.log10(spec.nsm / G_SPHERE_LIMIT)
        out[key] = {
            **asdict(spec),
            "nsm_rounded": round(spec.nsm, 6),
            "mse_reduction_vs_z_pct": round(mse_reduction_pct, 3),
            "snr_gain_db_vs_z": round(snr_gain_db, 3),
            "rate_saving_bits_per_dim_vs_z": round(rate_saving_bpd, 4),
            "gap_to_infinite_sphere_limit_db": round(gap_to_sphere_db, 3),
        }
    return out


def check_nemochonk_lattice_alignment() -> dict[str, Any]:
    """Verify exact divisibility of NemoChonk-Nano tensor dimensions by A2 (2), E8 (8), and Leech (24)."""
    dims = {
        "head_dim": NEMO_CHONK_NANO_95B.head_dim,
        "latent_moe_dim": NANO_LATENT_MOE_DIM,
        "vocab_size": NEMO_CHONK_NANO_95B.vocab_size,
        "num_routed_experts": NANO_TOTAL_EXPERTS,
    }
    alignment: dict[str, dict[str, Any]] = {}
    for name, dim_val in dims.items():
        alignment[name] = {
            "dim": dim_val,
            "divisible_by_A2_2": (dim_val % 2 == 0),
            "divisible_by_E8_8": (dim_val % 8 == 0),
            "divisible_by_Leech_24": (dim_val % 24 == 0),
            "e8_blocks": dim_val // 8,
            "leech_blocks": dim_val // 24,
            "leech_remainder": dim_val % 24,
        }
    return {
        "model_id": NEMO_CHONK_NANO_95B.model_id,
        "dimensions": alignment,
        "key_finding": (
            "E8 (dim=8) divides every key NemoChonk-Nano dimension cleanly (head_dim=256 -> 32 blocks, "
            "latent_moe=768 -> 96 blocks). Leech (dim=24) divides latent_moe=768 cleanly (32 blocks) "
            "for MoE weights, but does NOT divide head_dim=256 (remainder 16), making A2/E8 strictly "
            "cleaner for KV cache while Leech applies to MoE expert weight matrices."
        ),
    }


def estimate_nemochonk_lattice_variant(
    *,
    variant_id: str,
    expert_keep_ratio: float,
    lattice: str,
    routed_bpw: float,
    dense_gib: float = 4.10,
    context_tokens: int = 8_192,
    include_scale_overhead_pct: float = 3.5,
) -> dict[str, Any]:
    """Compute exact memory footprint & HiveMind hardware fit for a quantized/pruned NemoChonk-Nano variant."""
    if len(JEPA_X_SPECIALIST_REGISTRY) != EXPECTED_SPECIALIST_COUNT:
        raise RuntimeError(
            f"JEPA_X_SPECIALIST_REGISTRY invariant violated: expected {EXPECTED_SPECIALIST_COUNT}"
        )
    if not (0.10 <= expert_keep_ratio <= 1.0):
        raise ValueError("expert_keep_ratio must be in [0.10, 1.0]")
    if lattice not in LATTICE_SPECS:
        raise KeyError(f"Unknown lattice {lattice!r}")
    if not (0.75 <= routed_bpw <= 8.0):
        raise ValueError("routed_bpw must be in [0.75, 8.0]")

    kept_experts = int(round(NANO_TOTAL_EXPERTS * expert_keep_ratio))
    routed_params_b = NANO_ROUTED_MOE_PARAMS_B * expert_keep_ratio
    total_text_params_b = NANO_TEXT_DENSE_PARAMS_B + routed_params_b

    raw_routed_gib = (routed_params_b * 1e9 * routed_bpw) / (8.0 * (1024.0**3))
    routed_with_scales_gib = raw_routed_gib * (1.0 + include_scale_overhead_pct / 100.0)
    kv_info = compute_kv_and_state_mib(NEMO_CHONK_NANO_95B, context_tokens=context_tokens, fp8_kv_cache=False)
    kv_state_gib = kv_info["total_kv_plus_state_mib"] / 1024.0
    runtime_scratch_gib = 0.50
    total_footprint_gib = dense_gib + routed_with_scales_gib + kv_state_gib + runtime_scratch_gib

    # Evaluate against HiveMind's key constrained hardware envelopes
    t4 = HIVEMIND_HARDWARE_PROFILES["gcp-t4-agora-node1"]
    t4_usable_vram_gib = (t4.vram_total_mib - T4_MIN_FREE_VRAM_MIB) / 1024.0
    t4_usable_ram_gib = t4.host_ram_gib - t4.ram_os_reserve_gib

    rtx2070_32 = HIVEMIND_HARDWARE_PROFILES["local-rtx2070-32gb"]
    rtx2070_usable_vram_gib = (rtx2070_32.vram_total_mib - rtx2070_32.vram_reserve_floor_mib) / 1024.0
    rtx2070_usable_ram_gib = rtx2070_32.host_ram_gib - rtx2070_32.ram_os_reserve_gib

    mac32_def = HIVEMIND_HARDWARE_PROFILES["macos-apple-silicon-32gb-default"]
    mac32_metal_usable_gib = mac32_def.metal_wired_limit_gib - (mac32_def.vram_reserve_floor_mib / 1024.0)
    mac32_ram_usable_gib = mac32_def.host_ram_gib - mac32_def.ram_os_reserve_gib

    gpu_anchor_gib = dense_gib + kv_state_gib

    fits = {
        "gcp_t4_full_vram_under_4300mib_floor": total_footprint_gib <= t4_usable_vram_gib,
        "gcp_t4_hybrid_cpu_moe_zero_swap": (
            gpu_anchor_gib <= t4_usable_vram_gib and routed_with_scales_gib <= t4_usable_ram_gib
        ),
        "rtx2070_8gb_plus_32gb_ram_hybrid_zero_swap": (
            gpu_anchor_gib <= rtx2070_usable_vram_gib and routed_with_scales_gib <= rtx2070_usable_ram_gib
        ),
        "macos_32gb_default_metal_zero_sysctl": total_footprint_gib <= mac32_metal_usable_gib,
        "macos_32gb_unified_ram_zero_swap": total_footprint_gib <= mac32_ram_usable_gib,
        "single_24gb_gpu_full_vram": total_footprint_gib <= 22.5,
        "single_32gb_rtx5090_full_vram": total_footprint_gib <= 30.0,
    }

    return {
        "variant_id": variant_id,
        "lattice": lattice,
        "expert_keep_ratio": expert_keep_ratio,
        "kept_experts": kept_experts,
        "total_experts": NANO_TOTAL_EXPERTS,
        "total_text_params_b": round(total_text_params_b, 2),
        "routed_params_b": round(routed_params_b, 2),
        "routed_bpw": routed_bpw,
        "dense_gib": round(dense_gib, 2),
        "routed_with_scales_gib": round(routed_with_scales_gib, 2),
        "kv_and_state_gib": round(kv_state_gib, 3),
        "total_footprint_gib": round(total_footprint_gib, 2),
        "hardware_fits": fits,
        "is_pruned_hypothesis": expert_keep_ratio < 1.0,
        "engineering_readiness": (
            "decoder_exists_needs_fused_gpu_kernel"
            if LATTICE_SPECS[lattice].decoder_implemented_in_hivemind
            else "needs_golay_g24_decoder_and_fused_gpu_kernel"
        ),
    }


def build_lattice_compression_report(*, context_tokens: int = 8_192) -> dict[str, Any]:
    """Generate the SHA-256-sealed CPU report comparing E8, Leech, and KLT/Hadamard codecs on NemoChonk."""
    scenarios = [
        estimate_nemochonk_lattice_variant(
            variant_id="nano-full-e8-2.0bpw",
            expert_keep_ratio=1.0,
            lattice="E8",
            routed_bpw=2.0,
            dense_gib=4.10,
            context_tokens=context_tokens,
        ),
        estimate_nemochonk_lattice_variant(
            variant_id="nano-full-leech-1.5bpw",
            expert_keep_ratio=1.0,
            lattice="Leech",
            routed_bpw=1.5,
            dense_gib=4.10,
            context_tokens=context_tokens,
        ),
        estimate_nemochonk_lattice_variant(
            variant_id="nano-light-50pct-e8-3.0bpw",
            expert_keep_ratio=0.50,
            lattice="E8",
            routed_bpw=3.0,
            dense_gib=4.10,
            context_tokens=context_tokens,
        ),
        estimate_nemochonk_lattice_variant(
            variant_id="nano-light-50pct-e8-2.0bpw",
            expert_keep_ratio=0.50,
            lattice="E8",
            routed_bpw=2.0,
            dense_gib=4.10,
            context_tokens=context_tokens,
        ),
        estimate_nemochonk_lattice_variant(
            variant_id="nano-light-31pct-e8-2.0bpw",
            expert_keep_ratio=160 / 512,
            lattice="E8",
            routed_bpw=2.0,
            dense_gib=3.60,
            context_tokens=context_tokens,
        ),
        estimate_nemochonk_lattice_variant(
            variant_id="nano-light-31pct-leech-1.5bpw",
            expert_keep_ratio=160 / 512,
            lattice="Leech",
            routed_bpw=1.5,
            dense_gib=3.60,
            context_tokens=context_tokens,
        ),
    ]

    report: dict[str, Any] = {
        "schema": MISTRAL5_LATTICE_EVAL_SCHEMA,
        "mode": "cpu_analytical_study_only",
        "t4_gpu_used_mib": 0,
        "specialist_registry_count": len(JEPA_X_SPECIALIST_REGISTRY),
        "t4_usable_vram_gib": round((15_360 - T4_MIN_FREE_VRAM_MIB) / 1024.0, 2),
        "lattice_shaping_metrics": compute_lattice_shaping_metrics(),
        "nemochonk_alignment": check_nemochonk_lattice_alignment(),
        "scenarios": scenarios,
        "universal_lattice_codec_assessment": {
            "already_available": [
                "Exact Conway-Sloane E8/A2/Dn decoders in hivemind.compress.lattice_quantizer (0 mismatches in 3e6 brute-force checks; Zenodo 10.5281/zenodo.23295142).",
                "Factorised rate/entropy accounting for fair equal-byte lattice vs scalar comparisons.",
                "Incoherence rotation pipeline (H1.5/H1.10 per-head KLT/Hadamard + E8; H1.6 zero-transform A2 per 2D RoPE plane).",
                "Certified E8 covering-radius bounds & Leech Epstein-zeta dominance certifiers (certified_lattice_bridge.py, niemeier_zeta_certifier.py).",
            ],
            "missing_engineering_gaps": [
                "Fused CUDA/Metal/llama.cpp GEMV dequantization kernel for 2-bit E8P LUT (currently float64 NumPy/PyTorch reference).",
                "Fast Golay G24 / Turyn 3xE8 nearest-point decoder for Leech Lambda_24 (not yet implemented in HiveMind).",
                "Empirical calibration & GWAYA accuracy verification of domain-pruned MoE experts (256/512 or 160/512) on NemoChonk-Nano.",
            ],
            "recommended_priority": (
                "1) Prioritize KLT/Hadamard incoherence + E8 (2.0 bpw) FIRST over Leech: captures ~64% of Leech's "
                "total dB gain (+0.654 dB vs +1.028 dB) with SRAM-LUT decoding and existing decoders. "
                "2) Combine E8 (2.0-3.0 bpw) with scientific domain MoE pruning (Nano-Light 50% = 256/512 experts) to fit "
                "100% in macOS 32 GiB default Metal (15.15-20.27 GiB) and RTX 2070 + 32 GiB RAM (zero upgrade). "
                "3) Reserve Leech Lambda_24 (1.5 bpw) for cold expert archival or extreme T4-VRAM Nano-Light-31% (9.21 GiB) "
                "only after E8P kernel & MoE pruning prove <= 10% false-VERIFIED under GWAYA."
            ),
        },
    }
    blob = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    report["receipt_sha256"] = hashlib.sha256(blob).hexdigest()
    return report
