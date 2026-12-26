# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Deterministic CPU feasibility & license-compliance evaluator for Mistral 5 (NemoChonk) in HiveMind.

Evaluates whether `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B total / 6.7B active)
and `mistralai/NemoChonk-Flash-422B-A24B-Preview` (422.1B total / 24.1B active) fit on
HiveMind's hardware envelopes (GCP Tesla T4 under the AGENTS.md 4,300 MiB VRAM floor,
local RTX 2070 / RTX 3060 / RTX 5090 workstations with CPU MoE expert offloading, or
API relay escalation), and enforces the Mistral 5 Ecosystem Open-Weight License MaaS
boundaries fail-closed.

All architectural constants are taken directly from the official Hugging Face
`params.json`, safetensors blob sizes, `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`,
and `LICENSE.md` inspected on 2026-12-24. Zero GPU, zero torch, zero network calls.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
from typing import Any

from hivemind.jepa.gwaya_jepa_x2_bridge import T4_MIN_FREE_VRAM_MIB
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY

MISTRAL5_FEASIBILITY_SCHEMA: str = "hivemind.mistral5_nemochonk.feasibility.v1"
EXPECTED_SPECIALIST_COUNT: int = 11
MISTRAL5_LICENSE_NAME: str = "mistral-5-ecosystem-open-weight-license"
MISTRAL5_REVENUE_CAP_USD: int = 1_000_000_000


class PlacementVerdict(str, Enum):
    """Honest hardware placement classification for one (model, quant, hardware) tuple."""

    FIT_FULL_GPU = "FIT_FULL_GPU"
    FIT_HYBRID_MOE_OFFLOAD = "FIT_HYBRID_MOE_OFFLOAD"
    FIT_SLOW_SSD_MMAP_RESEARCH_ONLY = "FIT_SLOW_SSD_MMAP_RESEARCH_ONLY"
    MARGINAL_LOW_BIT_NOT_RECOMMENDED = "MARGINAL_LOW_BIT_NOT_RECOMMENDED"
    INFEASIBLE = "INFEASIBLE"


class DeploymentMode(str, Enum):
    """Deployment patterns audited against the Mistral 5 Ecosystem Open-Weight License."""

    INTERNAL_RESEARCH_EVAL = "internal_research_eval"
    SCIENTIFIC_RESEARCH_LOCAL_HARNESS = "scientific_research_local_harness"
    EMBEDDED_HARNESS_PRODUCT = "embedded_harness_product"
    API_RELAY_TO_HOSTED_PROVIDER = "api_relay_to_hosted_provider"
    THIRD_PARTY_SELF_HOSTED_MAAS = "third_party_self_hosted_maas"


@dataclass(frozen=True)
class Mistral5ModelSpec:
    """Verified architectural specifications from official Hugging Face `params.json`."""

    model_id: str
    short_name: str
    total_params_b: float
    active_params_b: float
    n_layers: int
    full_sparse_mqa_layers: int
    n_kv_heads: int
    head_dim: int
    num_routed_experts: int
    experts_per_token: int
    num_shared_experts: int
    vocab_size: int
    max_context_tokens: int
    official_safetensors_gib: float
    vision_mmproj_f16_gib: float
    gdp_recurrent_state_mib: int
    non_expert_gpu_anchor_mib: int
    mtp_depth: int
    license_name: str = MISTRAL5_LICENSE_NAME


@dataclass(frozen=True)
class QuantizationProfile:
    """Measured or conservatively estimated weight footprint for a quantization format."""

    quant_id: str
    model_short_name: str
    weight_gib: float
    bits_per_weight_eff: float
    measured_from_hf_blobs: bool
    recommended_for_gwaya_gate: bool
    note: str
    supports_mmap_streaming: bool = True


@dataclass(frozen=True)
class HardwareProfile:
    """Target compute node in the HiveMind / SocrateAI ecosystem."""

    profile_id: str
    label: str
    gpu_name: str
    sm_arch: str
    vram_total_mib: int
    vram_reserve_floor_mib: int
    host_ram_gib: float
    ram_os_reserve_gib: float
    ram_bandwidth_gb_s: float
    gpu_bandwidth_gb_s: float
    native_fp8_fp4: bool
    unified_memory: bool = False
    metal_wired_limit_gib: float = 0.0
    ssd_mmap_bandwidth_gb_s: float = 0.0


NEMO_CHONK_NANO_95B = Mistral5ModelSpec(
    model_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
    short_name="nemochonk-nano-95b",
    total_params_b=95.2,
    active_params_b=6.7,
    n_layers=72,
    full_sparse_mqa_layers=8,
    n_kv_heads=1,
    head_dim=256,
    num_routed_experts=512,
    experts_per_token=10,
    num_shared_experts=1,
    vocab_size=262_144,
    max_context_tokens=1_048_576,
    official_safetensors_gib=58.94,
    vision_mmproj_f16_gib=3.11,
    gdp_recurrent_state_mib=256,
    non_expert_gpu_anchor_mib=3_900,
    mtp_depth=3,
)

NEMO_CHONK_FLASH_422B = Mistral5ModelSpec(
    model_id="mistralai/NemoChonk-Flash-422B-A24B-Preview",
    short_name="nemochonk-flash-422b",
    total_params_b=422.1,
    active_params_b=24.1,
    n_layers=92,
    full_sparse_mqa_layers=12,
    n_kv_heads=1,
    head_dim=256,
    num_routed_experts=512,
    experts_per_token=10,
    num_shared_experts=1,
    vocab_size=262_144,
    max_context_tokens=1_048_576,
    official_safetensors_gib=240.53,
    vision_mmproj_f16_gib=3.11,
    gdp_recurrent_state_mib=512,
    non_expert_gpu_anchor_mib=9_500,
    mtp_depth=3,
)

MISTRAL5_MODELS: dict[str, Mistral5ModelSpec] = {
    NEMO_CHONK_NANO_95B.short_name: NEMO_CHONK_NANO_95B,
    NEMO_CHONK_FLASH_422B.short_name: NEMO_CHONK_FLASH_422B,
}

MISTRAL5_QUANT_PROFILES: dict[str, QuantizationProfile] = {
    "nano-official-mxfp4": QuantizationProfile(
        quant_id="nano-official-mxfp4",
        model_short_name="nemochonk-nano-95b",
        weight_gib=58.94,
        bits_per_weight_eff=4.95,
        measured_from_hf_blobs=True,
        recommended_for_gwaya_gate=True,
        note="Official 4-shard MXFP4 routed experts + BF16 dense/attention (1x H100/H200 or 96+ GiB Mac).",
    ),
    "nano-gguf-ud-q4-k-xl": QuantizationProfile(
        quant_id="nano-gguf-ud-q4-k-xl",
        model_short_name="nemochonk-nano-95b",
        weight_gib=49.71,
        bits_per_weight_eff=4.28,
        measured_from_hf_blobs=True,
        recommended_for_gwaya_gate=True,
        note="unsloth 2-shard UD-Q4_K_XL (46.12 + 3.59 GiB; reported 99.0% KLD code top-1); sweet spot for 64+ GiB RAM or slow NVMe mmap on 32 GiB Mac.",
    ),
    "nano-gguf-ud-q3-k-xl": QuantizationProfile(
        quant_id="nano-gguf-ud-q3-k-xl",
        model_short_name="nemochonk-nano-95b",
        weight_gib=46.48,
        bits_per_weight_eff=4.00,
        measured_from_hf_blobs=True,
        recommended_for_gwaya_gate=True,
        note="unsloth UD-Q3_K_XL (reported 98.0% code top-1); fits 64 GiB RAM in-memory or 32 GiB Mac via slow SSD mmap.",
    ),
    "nano-gguf-ud-q2-k-xl": QuantizationProfile(
        quant_id="nano-gguf-ud-q2-k-xl",
        model_short_name="nemochonk-nano-95b",
        weight_gib=35.69,
        bits_per_weight_eff=3.07,
        measured_from_hf_blobs=True,
        recommended_for_gwaya_gate=False,
        note="unsloth UD-Q2_K_XL (38.33 GB; reported 94.6% code top-1); overflows 32 GiB Mac by ~10 GiB -> slow NVMe mmap for offline research, or in-RAM on 48-64 GiB Mac.",
    ),
    "nano-mlx-2bit-oq2e": QuantizationProfile(
        quant_id="nano-mlx-2bit-oq2e",
        model_short_name="nemochonk-nano-95b",
        weight_gib=36.0,
        bits_per_weight_eff=3.10,
        measured_from_hf_blobs=True,
        recommended_for_gwaya_gate=False,
        note="Apple Silicon MLX 2-bit dynamic quant (~36.0 GiB on disk, ~33.6-38.7 GB RAM); requires Metal residency (>= 48-64 GiB Mac, no llama.cpp mmap expert streaming).",
        supports_mmap_streaming=False,
    ),
    "nano-gguf-ud-iq2-xxs": QuantizationProfile(
        quant_id="nano-gguf-ud-iq2-xxs",
        model_short_name="nemochonk-nano-95b",
        weight_gib=24.92,
        bits_per_weight_eff=2.14,
        measured_from_hf_blobs=True,
        recommended_for_gwaya_gate=False,
        note="unsloth UD-IQ2_XXS (26.76 GB; reported 89.2% code top-1); fits 32 GiB Mac in unified RAM tightly (0 swap), experimental scientific research only behind GWAYA.",
    ),
    "nano-gguf-iq1-s": QuantizationProfile(
        quant_id="nano-gguf-iq1-s",
        model_short_name="nemochonk-nano-95b",
        weight_gib=22.27,
        bits_per_weight_eff=1.92,
        measured_from_hf_blobs=True,
        recommended_for_gwaya_gate=False,
        note="AtomicChat IQ1_S (23.91 GB); smallest GGUF fitting 32 GiB Mac in unified RAM without SSD swap, but severe 1-bit KLD/truncation risk -> experimental research only behind GWAYA.",
    ),
    "flash-official-mxfp4": QuantizationProfile(
        quant_id="flash-official-mxfp4",
        model_short_name="nemochonk-flash-422b",
        weight_gib=240.53,
        bits_per_weight_eff=4.67,
        measured_from_hf_blobs=True,
        recommended_for_gwaya_gate=True,
        note="Official 13-shard MXFP4/BF16 (8xH100 / 4xH200 / 2xB200 / 512 GiB Mac Studio).",
    ),
    "flash-gguf-q4-est": QuantizationProfile(
        quant_id="flash-gguf-q4-est",
        model_short_name="nemochonk-flash-422b",
        weight_gib=220.0,
        bits_per_weight_eff=4.27,
        measured_from_hf_blobs=False,
        recommended_for_gwaya_gate=True,
        note="Estimated Q4 GGUF footprint (~220 GiB); requires >= 256 GiB DDR5/Unified RAM or multi-GPU.",
    ),
}

HIVEMIND_HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "gcp-t4-agora-node1": HardwareProfile(
        profile_id="gcp-t4-agora-node1",
        label="GCP Spot Tesla T4 (socreateai-agora-hermes-node1)",
        gpu_name="NVIDIA Tesla T4",
        sm_arch="SM 7.5 (Turing)",
        vram_total_mib=15_360,
        vram_reserve_floor_mib=T4_MIN_FREE_VRAM_MIB,
        host_ram_gib=30.0,
        ram_os_reserve_gib=6.0,
        ram_bandwidth_gb_s=35.0,
        gpu_bandwidth_gb_s=320.0,
        native_fp8_fp4=False,
    ),
    "local-rtx2070-32gb": HardwareProfile(
        profile_id="local-rtx2070-32gb",
        label="Local Desktop RTX 2070 (8 GB) + 32 GiB DDR4",
        gpu_name="NVIDIA GeForce RTX 2070",
        sm_arch="SM 7.5 (Turing)",
        vram_total_mib=8_192,
        vram_reserve_floor_mib=1_024,
        host_ram_gib=32.0,
        ram_os_reserve_gib=6.0,
        ram_bandwidth_gb_s=45.0,
        gpu_bandwidth_gb_s=448.0,
        native_fp8_fp4=False,
    ),
    "local-rtx2070-64gb": HardwareProfile(
        profile_id="local-rtx2070-64gb",
        label="Local Desktop RTX 2070 (8 GB) + 64 GiB DDR4",
        gpu_name="NVIDIA GeForce RTX 2070",
        sm_arch="SM 7.5 (Turing)",
        vram_total_mib=8_192,
        vram_reserve_floor_mib=1_024,
        host_ram_gib=64.0,
        ram_os_reserve_gib=8.0,
        ram_bandwidth_gb_s=48.0,
        gpu_bandwidth_gb_s=448.0,
        native_fp8_fp4=False,
    ),
    "local-rtx2080-32gb": HardwareProfile(
        profile_id="local-rtx2080-32gb",
        label="Local Desktop RTX 2080 (8 GB GDDR6, SM 7.5) + 32 GiB DDR4",
        gpu_name="NVIDIA GeForce RTX 2080",
        sm_arch="SM 7.5 (Turing)",
        vram_total_mib=8_192,
        vram_reserve_floor_mib=1_024,
        host_ram_gib=32.0,
        ram_os_reserve_gib=6.0,
        ram_bandwidth_gb_s=48.0,
        gpu_bandwidth_gb_s=448.0,
        native_fp8_fp4=False,
    ),
    "local-rtx3060-64gb": HardwareProfile(
        profile_id="local-rtx3060-64gb",
        label="Local Desktop RTX 3060 (12 GB) + 64 GiB DDR5",
        gpu_name="NVIDIA GeForce RTX 3060 12GB",
        sm_arch="SM 8.6 (Ampere)",
        vram_total_mib=12_288,
        vram_reserve_floor_mib=1_536,
        host_ram_gib=64.0,
        ram_os_reserve_gib=8.0,
        ram_bandwidth_gb_s=75.0,
        gpu_bandwidth_gb_s=360.0,
        native_fp8_fp4=False,
    ),
    "volunteer-rtx5090-128gb": HardwareProfile(
        profile_id="volunteer-rtx5090-128gb",
        label="Volunteer High-Tier RTX 5090 (32 GB) + 128 GiB DDR5",
        gpu_name="NVIDIA GeForce RTX 5090",
        sm_arch="SM 12.0 (Blackwell)",
        vram_total_mib=32_768,
        vram_reserve_floor_mib=2_048,
        host_ram_gib=128.0,
        ram_os_reserve_gib=12.0,
        ram_bandwidth_gb_s=90.0,
        gpu_bandwidth_gb_s=1_792.0,
        native_fp8_fp4=True,
    ),
    "macos-apple-silicon-32gb-default": HardwareProfile(
        profile_id="macos-apple-silicon-32gb-default",
        label="macOS Apple Silicon (M1/M2/M3/M4 Pro/Max) 32 GiB Unified (default Metal limit)",
        gpu_name="Apple Silicon Integrated GPU (Metal)",
        sm_arch="Apple Silicon Unified (Metal)",
        vram_total_mib=21_845,
        vram_reserve_floor_mib=1_024,
        host_ram_gib=32.0,
        ram_os_reserve_gib=6.0,
        ram_bandwidth_gb_s=90.0,
        gpu_bandwidth_gb_s=200.0,
        native_fp8_fp4=False,
        unified_memory=True,
        metal_wired_limit_gib=21.33,
        ssd_mmap_bandwidth_gb_s=1.2,
    ),
    "macos-apple-silicon-32gb-tuned": HardwareProfile(
        profile_id="macos-apple-silicon-32gb-tuned",
        label="macOS Apple Silicon 32 GiB Unified (sysctl iogpu.wired_limit_mb=27648)",
        gpu_name="Apple Silicon Integrated GPU (Metal, tuned wired limit)",
        sm_arch="Apple Silicon Unified (Metal)",
        vram_total_mib=27_648,
        vram_reserve_floor_mib=1_024,
        host_ram_gib=32.0,
        ram_os_reserve_gib=5.0,
        ram_bandwidth_gb_s=90.0,
        gpu_bandwidth_gb_s=200.0,
        native_fp8_fp4=False,
        unified_memory=True,
        metal_wired_limit_gib=27.0,
        ssd_mmap_bandwidth_gb_s=1.2,
    ),
    "macos-apple-silicon-64gb-ref": HardwareProfile(
        profile_id="macos-apple-silicon-64gb-ref",
        label="macOS Apple Silicon (M-Max) 64 GiB Unified (reference comparison)",
        gpu_name="Apple Silicon Max GPU (Metal)",
        sm_arch="Apple Silicon Unified (Metal)",
        vram_total_mib=49_152,
        vram_reserve_floor_mib=2_048,
        host_ram_gib=64.0,
        ram_os_reserve_gib=8.0,
        ram_bandwidth_gb_s=140.0,
        gpu_bandwidth_gb_s=400.0,
        native_fp8_fp4=False,
        unified_memory=True,
        metal_wired_limit_gib=48.0,
        ssd_mmap_bandwidth_gb_s=1.5,
    ),
}


def compute_kv_and_state_mib(
    model: Mistral5ModelSpec,
    *,
    context_tokens: int = 8_192,
    fp8_kv_cache: bool = False,
) -> dict[str, float]:
    """Compute exact full-attention KV cache + GDP linear-attention state footprint (MiB).

    Mistral 5 uses only `8 / 72` (Nano) or `12 / 92` (Flash) full sparse-MQA layers with
    `n_kv_heads = 1` and `head_dim = 256`, making KV cache very compact even at long context.
    """
    if context_tokens <= 0 or context_tokens > model.max_context_tokens:
        raise ValueError(f"context_tokens must be in [1, {model.max_context_tokens}], got {context_tokens}")
    bytes_per_elem = 1 if fp8_kv_cache else 2
    kv_bytes_per_token = 2 * model.full_sparse_mqa_layers * model.n_kv_heads * model.head_dim * bytes_per_elem
    kv_mib = (kv_bytes_per_token * context_tokens) / (1024 * 1024)
    total_mib = kv_mib + float(model.gdp_recurrent_state_mib)
    return {
        "context_tokens": float(context_tokens),
        "kv_bytes_per_token": float(kv_bytes_per_token),
        "kv_cache_mib": round(kv_mib, 2),
        "gdp_state_mib": float(model.gdp_recurrent_state_mib),
        "total_kv_plus_state_mib": round(total_mib, 2),
    }


def estimate_decode_tok_s_range(
    model: Mistral5ModelSpec,
    quant: QuantizationProfile,
    hw: HardwareProfile,
    *,
    full_gpu: bool,
    ssd_miss_fraction: float = 0.0,
) -> tuple[float, float]:
    """Conservative memory-bandwidth ceiling estimate (low, high) in tokens/sec (unmeasured analytical bound)."""
    active_gb = (model.active_params_b * quant.bits_per_weight_eff) / 8.0
    if ssd_miss_fraction > 0.0 and hw.ssd_mmap_bandwidth_gb_s > 0.0:
        ssd_read_gb = max(0.05, active_gb * 0.85 * ssd_miss_fraction)
        return (
            round((hw.ssd_mmap_bandwidth_gb_s * 0.40) / ssd_read_gb, 2),
            round((hw.ssd_mmap_bandwidth_gb_s * 1.10) / ssd_read_gb, 2),
        )
    # 1-bit / 2-bit i-quants incur extra lookup/dequantization compute overhead
    dequant_factor = 0.65 if quant.bits_per_weight_eff < 2.5 else 1.0
    if full_gpu:
        bw = hw.gpu_bandwidth_gb_s * dequant_factor
        return round((bw * 0.45) / active_gb, 1), round((bw * 0.70) / active_gb, 1)
    # Hybrid MoE offload: active routed experts (~85% of active weights) stream from host RAM
    cpu_active_gb = active_gb * 0.85
    bw = hw.ram_bandwidth_gb_s * dequant_factor
    return round((bw * 0.45) / cpu_active_gb, 1), round((bw * 0.72) / cpu_active_gb, 1)


def _evaluate_unified_memory_placement(
    model: Mistral5ModelSpec,
    quant: QuantizationProfile,
    hw: HardwareProfile,
    *,
    kv_info: dict[str, float],
    vision_mib: float,
    allow_ssd_mmap_offload: bool,
) -> dict[str, Any]:
    """Evaluate placement on an Apple Silicon unified-memory machine (single shared RAM/Metal pool)."""
    usable_ram_gib = hw.host_ram_gib - hw.ram_os_reserve_gib
    wired_usable_gib = max(0.0, hw.metal_wired_limit_gib - (hw.vram_reserve_floor_mib / 1024.0))
    usable_vram_mib = int(round(wired_usable_gib * 1024.0))
    kv_plus_state_gib = kv_info["total_kv_plus_state_mib"] / 1024.0
    vision_gib = vision_mib / 1024.0
    runtime_scratch_gib = 0.5
    total_unified_need_gib = quant.weight_gib + kv_plus_state_gib + vision_gib + runtime_scratch_gib
    gpu_anchor_gib = (model.non_expert_gpu_anchor_mib / 1024.0) + kv_plus_state_gib + vision_gib
    gpu_anchor_mib = gpu_anchor_gib * 1024.0

    # 1) Fits completely inside Metal wired unified memory (zero swap, zero CPU expert split)
    if total_unified_need_gib <= min(wired_usable_gib, usable_ram_gib):
        tok_lo, tok_hi = estimate_decode_tok_s_range(model, quant, hw, full_gpu=True)
        if quant.recommended_for_gwaya_gate:
            verdict = PlacementVerdict.FIT_FULL_GPU
            reason = (
                f"Fits entirely in macOS Metal wired unified memory ({total_unified_need_gib:.2f} GiB <= "
                f"{min(wired_usable_gib, usable_ram_gib):.2f} GiB usable; analytical ceiling {tok_lo}-{tok_hi} tok/s)."
            )
        else:
            verdict = PlacementVerdict.MARGINAL_LOW_BIT_NOT_RECOMMENDED
            reason = (
                f"Fits in macOS Metal wired unified memory with 0 SSD swap ({total_unified_need_gib:.2f} GiB <= "
                f"{min(wired_usable_gib, usable_ram_gib):.2f} GiB), but extreme low-bit quantization ({quant.bits_per_weight_eff:.2f} bpw) "
                "degrades syntax/reasoning; restrict to experimental scientific research behind fail-closed GWAYA."
            )
        return {
            "profile_id": hw.profile_id,
            "model_id": model.model_id,
            "quant_id": quant.quant_id,
            "verdict": verdict.value,
            "unified_memory": True,
            "usable_vram_mib": usable_vram_mib,
            "required_gpu_mib": round(total_unified_need_gib * 1024.0, 1),
            "required_cpu_ram_gib": 0.0,
            "ssd_overflow_gib": 0.0,
            "usable_ram_gib": round(usable_ram_gib, 2),
            "kv_and_state": kv_info,
            "est_decode_tok_s_analytical_unmeasured": [tok_lo, tok_hi],
            "t4_floor_respected": True,
            "reason": reason,
        }

    # 2) Fits in unified RAM without SSD swap by splitting Metal anchor + CPU unified RAM experts
    if total_unified_need_gib <= usable_ram_gib and gpu_anchor_gib <= wired_usable_gib:
        routed_cpu_gib = max(0.0, total_unified_need_gib - gpu_anchor_gib)
        tok_lo, tok_hi = estimate_decode_tok_s_range(model, quant, hw, full_gpu=False)
        if quant.recommended_for_gwaya_gate:
            verdict = PlacementVerdict.FIT_HYBRID_MOE_OFFLOAD
            reason = (
                f"Fits in unified RAM with 0 SSD swap via Metal anchor ({gpu_anchor_gib:.2f} GiB) + CPU unified RAM "
                f"({routed_cpu_gib:.2f} GiB, total {total_unified_need_gib:.2f} <= {usable_ram_gib:.2f} GiB)."
            )
        else:
            verdict = PlacementVerdict.MARGINAL_LOW_BIT_NOT_RECOMMENDED
            reason = (
                f"Fits in 32 GiB unified RAM with 0 SSD swap via Metal+CPU split ({total_unified_need_gib:.2f} <= "
                f"{usable_ram_gib:.2f} GiB usable), bypassing macOS default Metal wired cap ({wired_usable_gib:.2f} GiB), "
                f"but {quant.bits_per_weight_eff:.2f} bpw degrades accuracy; experimental scientific research only behind GWAYA."
            )
        return {
            "profile_id": hw.profile_id,
            "model_id": model.model_id,
            "quant_id": quant.quant_id,
            "verdict": verdict.value,
            "unified_memory": True,
            "usable_vram_mib": usable_vram_mib,
            "required_gpu_mib": round(gpu_anchor_mib, 1),
            "required_cpu_ram_gib": round(routed_cpu_gib, 2),
            "ssd_overflow_gib": 0.0,
            "usable_ram_gib": round(usable_ram_gib, 2),
            "kv_and_state": kv_info,
            "est_decode_tok_s_analytical_unmeasured": [tok_lo, tok_hi],
            "t4_floor_respected": True,
            "reason": reason,
        }

    # 3) Slow NVMe SSD mmap expert streaming (llama.cpp --mmap) for offline scientific batch research only
    max_mmap_weight_gib = usable_ram_gib * 2.2
    if (
        allow_ssd_mmap_offload
        and quant.supports_mmap_streaming
        and hw.ssd_mmap_bandwidth_gb_s > 0.0
        and gpu_anchor_gib <= wired_usable_gib
        and (gpu_anchor_gib + 4.0) <= usable_ram_gib
        and quant.weight_gib <= max_mmap_weight_gib
    ):
        routed_total_gib = max(0.1, quant.weight_gib - (model.non_expert_gpu_anchor_mib / 1024.0))
        ram_cached_experts_gib = max(0.0, usable_ram_gib - gpu_anchor_gib - 1.0)
        ssd_overflow_gib = max(0.0, routed_total_gib - ram_cached_experts_gib)
        miss_frac = min(1.0, max(0.15, ssd_overflow_gib / routed_total_gib))
        tok_lo, tok_hi = estimate_decode_tok_s_range(
            model,
            quant,
            hw,
            full_gpu=False,
            ssd_miss_fraction=miss_frac,
        )
        return {
            "profile_id": hw.profile_id,
            "model_id": model.model_id,
            "quant_id": quant.quant_id,
            "verdict": PlacementVerdict.FIT_SLOW_SSD_MMAP_RESEARCH_ONLY.value,
            "unified_memory": True,
            "usable_vram_mib": usable_vram_mib,
            "required_gpu_mib": round(gpu_anchor_mib, 1),
            "required_cpu_ram_gib": round(ram_cached_experts_gib, 2),
            "ssd_overflow_gib": round(ssd_overflow_gib, 2),
            "usable_ram_gib": round(usable_ram_gib, 2),
            "kv_and_state": kv_info,
            "est_decode_tok_s_analytical_unmeasured": [tok_lo, tok_hi],
            "t4_floor_respected": True,
            "reason": (
                f"Slow NVMe SSD mmap streaming (llama.cpp --mmap): {gpu_anchor_gib:.2f} GiB Metal anchor + "
                f"{ram_cached_experts_gib:.2f} GiB RAM page-cache + {ssd_overflow_gib:.2f} GiB NVMe overflow "
                f"(analytical ceiling {tok_lo}-{tok_hi} tok/s, unmeasured). Viable ONLY for offline batch scientific "
                "research behind GWAYA (non-interactive, monitor SSD wear)."
            ),
        }

    reasons: list[str] = []
    if not quant.supports_mmap_streaming:
        reasons.append(
            f"Format requires full Metal residency (no llama.cpp mmap streaming) and {total_unified_need_gib:.2f} GiB > "
            f"{usable_ram_gib:.2f} GiB usable unified RAM"
        )
    elif quant.weight_gib > max_mmap_weight_gib:
        reasons.append(
            f"Weights {quant.weight_gib:.2f} GiB exceed 2.2x usable unified RAM cap ({max_mmap_weight_gib:.2f} GiB); "
            "catastrophic SSD thrashing"
        )
    else:
        reasons.append(
            f"Unified memory need {total_unified_need_gib:.2f} GiB > usable unified RAM {usable_ram_gib:.2f} GiB "
            "(enable allow_ssd_mmap_offload for slow offline batch research)"
        )
    return {
        "profile_id": hw.profile_id,
        "model_id": model.model_id,
        "quant_id": quant.quant_id,
        "verdict": PlacementVerdict.INFEASIBLE.value,
        "unified_memory": True,
        "usable_vram_mib": usable_vram_mib,
        "required_gpu_mib": round(gpu_anchor_mib, 1),
        "required_cpu_ram_gib": round(max(0.0, quant.weight_gib - (model.non_expert_gpu_anchor_mib / 1024.0)), 2),
        "ssd_overflow_gib": round(max(0.0, total_unified_need_gib - usable_ram_gib), 2),
        "usable_ram_gib": round(usable_ram_gib, 2),
        "kv_and_state": kv_info,
        "est_decode_tok_s_analytical_unmeasured": [0.0, 0.0],
        "t4_floor_respected": True,
        "reason": "; ".join(reasons),
    }


def evaluate_mistral5_placement(
    quant: QuantizationProfile,
    hw: HardwareProfile,
    *,
    context_tokens: int = 8_192,
    include_vision: bool = False,
    allow_ssd_mmap_offload: bool = True,
) -> dict[str, Any]:
    """Evaluate exact fit of `(quant, hw)` respecting VRAM floor, unified memory, and host RAM reserves."""
    if len(JEPA_X_SPECIALIST_REGISTRY) != EXPECTED_SPECIALIST_COUNT:
        raise RuntimeError(
            f"JEPA_X_SPECIALIST_REGISTRY invariant violated: expected {EXPECTED_SPECIALIST_COUNT}"
        )
    model = MISTRAL5_MODELS[quant.model_short_name]
    kv_info = compute_kv_and_state_mib(model, context_tokens=context_tokens, fp8_kv_cache=hw.native_fp8_fp4)
    vision_mib = (model.vision_mmproj_f16_gib * 1024.0) if include_vision else 0.0

    if hw.unified_memory:
        return _evaluate_unified_memory_placement(
            model,
            quant,
            hw,
            kv_info=kv_info,
            vision_mib=vision_mib,
            allow_ssd_mmap_offload=allow_ssd_mmap_offload,
        )

    usable_vram_mib = hw.vram_total_mib - hw.vram_reserve_floor_mib
    usable_ram_gib = hw.host_ram_gib - hw.ram_os_reserve_gib
    weight_mib = quant.weight_gib * 1024.0
    full_gpu_need_mib = weight_mib + kv_info["total_kv_plus_state_mib"] + vision_mib + 1_024.0

    # Check full-GPU fit first
    if full_gpu_need_mib <= usable_vram_mib:
        tok_lo, tok_hi = estimate_decode_tok_s_range(model, quant, hw, full_gpu=True)
        if quant.recommended_for_gwaya_gate:
            verdict = PlacementVerdict.FIT_FULL_GPU
            reason = "Fits entirely in usable GPU VRAM with headroom preserved."
        else:
            verdict = PlacementVerdict.MARGINAL_LOW_BIT_NOT_RECOMMENDED
            reason = (
                f"Fits entirely in usable GPU VRAM ({full_gpu_need_mib:.0f} MiB <= {usable_vram_mib} MiB), "
                f"but low-bit quantization ({quant.bits_per_weight_eff:.2f} bpw) degrades verification reliability; "
                "experimental research only behind GWAYA."
            )
        return {
            "profile_id": hw.profile_id,
            "model_id": model.model_id,
            "quant_id": quant.quant_id,
            "verdict": verdict.value,
            "unified_memory": False,
            "usable_vram_mib": usable_vram_mib,
            "required_gpu_mib": round(full_gpu_need_mib, 1),
            "required_cpu_ram_gib": 0.0,
            "ssd_overflow_gib": 0.0,
            "usable_ram_gib": round(usable_ram_gib, 2),
            "kv_and_state": kv_info,
            "est_decode_tok_s_analytical_unmeasured": [tok_lo, tok_hi],
            "t4_floor_respected": True,
            "reason": reason,
        }

    # Hybrid MoE CPU-expert offload: non-expert anchor + KV/GDP + optional vision on GPU; routed experts in host RAM
    gpu_anchor_mib = float(model.non_expert_gpu_anchor_mib) + kv_info["total_kv_plus_state_mib"] + vision_mib
    routed_cpu_gib = max(0.0, quant.weight_gib - (model.non_expert_gpu_anchor_mib / 1024.0))
    gpu_ok = gpu_anchor_mib <= usable_vram_mib
    ram_ok = routed_cpu_gib <= usable_ram_gib

    if gpu_ok and ram_ok:
        tok_lo, tok_hi = estimate_decode_tok_s_range(model, quant, hw, full_gpu=False)
        if not quant.recommended_for_gwaya_gate:
            verdict = PlacementVerdict.MARGINAL_LOW_BIT_NOT_RECOMMENDED
            reason = (
                f"Fits via CPU MoE offload ({gpu_anchor_mib:.0f} MiB GPU + {routed_cpu_gib:.2f} GiB RAM), "
                "but sub-3-bit quantization degrades code/verification reliability; not recommended for GWAYA."
            )
        else:
            verdict = PlacementVerdict.FIT_HYBRID_MOE_OFFLOAD
            reason = (
                f"Viable asynchronous local Senior Teacher via llama.cpp MoE CPU-expert offload "
                f"({gpu_anchor_mib:.0f} MiB GPU + {routed_cpu_gib:.2f} GiB host RAM; analytical ceiling {tok_lo}-{tok_hi} tok/s)."
            )
        return {
            "profile_id": hw.profile_id,
            "model_id": model.model_id,
            "quant_id": quant.quant_id,
            "verdict": verdict.value,
            "unified_memory": False,
            "usable_vram_mib": usable_vram_mib,
            "required_gpu_mib": round(gpu_anchor_mib, 1),
            "required_cpu_ram_gib": round(routed_cpu_gib, 2),
            "ssd_overflow_gib": 0.0,
            "usable_ram_gib": round(usable_ram_gib, 2),
            "kv_and_state": kv_info,
            "est_decode_tok_s_analytical_unmeasured": [tok_lo, tok_hi],
            "t4_floor_respected": True,
            "reason": reason,
        }

    reasons: list[str] = []
    if not gpu_ok:
        reasons.append(f"GPU anchor {gpu_anchor_mib:.0f} MiB > usable VRAM {usable_vram_mib} MiB")
    if not ram_ok:
        reasons.append(f"CPU MoE experts {routed_cpu_gib:.2f} GiB > usable host RAM {usable_ram_gib:.2f} GiB")
    return {
        "profile_id": hw.profile_id,
        "model_id": model.model_id,
        "quant_id": quant.quant_id,
        "verdict": PlacementVerdict.INFEASIBLE.value,
        "unified_memory": False,
        "usable_vram_mib": usable_vram_mib,
        "required_gpu_mib": round(gpu_anchor_mib, 1),
        "required_cpu_ram_gib": round(routed_cpu_gib, 2),
        "ssd_overflow_gib": 0.0,
        "usable_ram_gib": round(usable_ram_gib, 2),
        "kv_and_state": kv_info,
        "est_decode_tok_s_analytical_unmeasured": [0.0, 0.0],
        "t4_floor_respected": hw.profile_id != "gcp-t4-agora-node1" or gpu_ok,
        "reason": "; ".join(reasons),
    }


def evaluate_mistral5_license_compliance(
    mode: DeploymentMode,
    *,
    annual_revenue_usd: int = 0,
    has_commercial_license: bool = False,
    expose_raw_third_party_api: bool = False,
) -> dict[str, Any]:
    """Fail-closed policy check against Mistral 5 Ecosystem Open-Weight License (§2 & §3)."""
    if annual_revenue_usd < 0:
        raise ValueError("annual_revenue_usd must be non-negative")
    if has_commercial_license:
        return {
            "mode": mode.value,
            "allowed": True,
            "requires_commercial_license": False,
            "clause": "Commercial agreement held",
            "note": "Explicit commercial license covers all deployment modes.",
        }
    if mode is DeploymentMode.API_RELAY_TO_HOSTED_PROVIDER:
        return {
            "mode": mode.value,
            "allowed": True,
            "requires_commercial_license": False,
            "clause": "Section 2(b) mere relaying & Section 3(b) official products",
            "note": "Relaying escalation calls to Mistral API or OpenRouter is explicitly excluded from MaaS.",
        }
    if expose_raw_third_party_api or mode is DeploymentMode.THIRD_PARTY_SELF_HOSTED_MAAS:
        return {
            "mode": mode.value,
            "allowed": False,
            "requires_commercial_license": True,
            "clause": "Section 2(i) Model-as-a-Service restriction",
            "note": (
                "REFUSED fail-closed: self-hosting Mistral 5 weights to expose raw third-party inference or "
                "fine-tuning APIs (even under a research label, e.g. public MaaS via hivemind-openrouter) "
                "requires a separate commercial Mistral license."
            ),
        }
    if mode is DeploymentMode.INTERNAL_RESEARCH_EVAL:
        return {
            "mode": mode.value,
            "allowed": True,
            "requires_commercial_license": False,
            "clause": "Section 3(a) internal evaluation / Section 2 non-MaaS",
            "note": "Permitted free of charge for internal research, benchmarking, and fine-tuning (no third-party access).",
        }
    if annual_revenue_usd > MISTRAL5_REVENUE_CAP_USD:
        return {
            "mode": mode.value,
            "allowed": False,
            "requires_commercial_license": True,
            "clause": "Section 2(ii) > $1B revenue cap",
            "note": "Organizations with > $1B consecutive 12-month revenue require a commercial Mistral agreement.",
        }
    if mode is DeploymentMode.SCIENTIFIC_RESEARCH_LOCAL_HARNESS:
        return {
            "mode": mode.value,
            "allowed": True,
            "requires_commercial_license": False,
            "clause": "Section 3(a) research/eval & Section 2(a) embedded non-MaaS scientific harness",
            "note": (
                "Permitted free of charge for HiveMind Scientific Research-Only mode: local execution on each "
                "researcher's own machine (macOS 32 GiB+ / RTX) or strictly embedded inside the GWAYA scientific "
                "verifier (Lean 4, Quantum, Bio, CWE) with zero raw third-party API exposure and revenue <= $1B."
            ),
        }
    return {
        "mode": mode.value,
        "allowed": True,
        "requires_commercial_license": False,
        "clause": "Section 2(a) embedded end-user product/harness exception",
        "note": "Allowed when model is strictly embedded inside a specific harness (e.g. GWAYA verifier) without raw third-party API control.",
    }


def build_mistral5_feasibility_matrix(*, context_tokens: int = 8_192) -> dict[str, Any]:
    """Generate the complete SHA-256-sealed CPU feasibility & license compliance report."""
    evaluations: list[dict[str, Any]] = []
    for hw_id in (
        "gcp-t4-agora-node1",
        "local-rtx2070-32gb",
        "local-rtx2070-64gb",
        "local-rtx3060-64gb",
        "volunteer-rtx5090-128gb",
    ):
        hw = HIVEMIND_HARDWARE_PROFILES[hw_id]
        for q_id in ("nano-gguf-ud-q4-k-xl", "nano-gguf-ud-iq2-xxs", "flash-gguf-q4-est"):
            evaluations.append(
                evaluate_mistral5_placement(
                    MISTRAL5_QUANT_PROFILES[q_id],
                    hw,
                    context_tokens=context_tokens,
                )
            )

    for hw_id in (
        "macos-apple-silicon-32gb-default",
        "macos-apple-silicon-32gb-tuned",
        "macos-apple-silicon-64gb-ref",
    ):
        hw = HIVEMIND_HARDWARE_PROFILES[hw_id]
        for q_id in (
            "nano-gguf-iq1-s",
            "nano-gguf-ud-iq2-xxs",
            "nano-gguf-ud-q2-k-xl",
            "nano-mlx-2bit-oq2e",
            "nano-gguf-ud-q4-k-xl",
            "flash-gguf-q4-est",
        ):
            evaluations.append(
                evaluate_mistral5_placement(
                    MISTRAL5_QUANT_PROFILES[q_id],
                    hw,
                    context_tokens=context_tokens,
                    allow_ssd_mmap_offload=True,
                )
            )

    license_checks = [evaluate_mistral5_license_compliance(m) for m in DeploymentMode]
    license_checks.append(
        evaluate_mistral5_license_compliance(
            DeploymentMode.SCIENTIFIC_RESEARCH_LOCAL_HARNESS,
            expose_raw_third_party_api=True,
        )
    )
    report: dict[str, Any] = {
        "schema": MISTRAL5_FEASIBILITY_SCHEMA,
        "mode": "cpu_analytical_study_only",
        "t4_gpu_used_mib": 0,
        "specialist_registry_count": len(JEPA_X_SPECIALIST_REGISTRY),
        "t4_min_free_vram_mib": T4_MIN_FREE_VRAM_MIB,
        "models": {k: asdict(v) for k, v in MISTRAL5_MODELS.items()},
        "quant_profiles": {k: asdict(v) for k, v in MISTRAL5_QUANT_PROFILES.items()},
        "evaluations": evaluations,
        "license_compliance": license_checks,
        "recommendation": {
            "gcp_t4_role": "KEEP qwen3.5:9b (MET 7.5% false-VERIFIED, 6,293 MiB) + JEPA-X2 DPO v4 judges; DO NOT load Mistral 5 weights on T4.",
            "local_rtx_role": "NemoChonk-Nano-95B-A7B (UD-Q4_K_XL, 49.71 GiB) via llama.cpp MoE CPU offload on RTX 2070/3060 + >= 64 GiB RAM as async open-weight Senior Teacher behind GWAYA.",
            "macos_32gb_scientific_role": (
                "Offer strictly in HiveMind Scientific Research-Only mode (License §3a/§2a, 0 raw public MaaS): "
                "(1) Zero-swap experimental in-RAM via UD-IQ2_XXS (24.92 GiB) or IQ1_S (22.27 GiB) with llama.cpp Metal+CPU split or sysctl iogpu.wired_limit_mb=27648, always gated fail-closed by GWAYA; "
                "(2) Slow overnight batch fidelity via UD-Q2_K_XL (35.69 GiB) or UD-Q4_K_XL (49.71 GiB) using llama.cpp --mmap NVMe expert streaming (~0.3-1.8 tok/s analytical, unmeasured). "
                "MLX 2-bit/3-bit requires >= 48-64 GiB unified RAM."
            ),
            "api_escalation_role": "NemoChonk-Flash-422B-A24B or Nano-95B via Mistral API / OpenRouter relay (0 MiB T4 VRAM, License §2(b) compliant) for escalated frontier tasks.",
            "maas_guardrail": "BLOCKED fail-closed on public self-hosted MaaS (even under a research label) unless a commercial Mistral license is acquired.",
        },
    }
    blob = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    report["receipt_sha256"] = hashlib.sha256(blob).hexdigest()
    return report
