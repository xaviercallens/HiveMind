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
    MARGINAL_LOW_BIT_NOT_RECOMMENDED = "MARGINAL_LOW_BIT_NOT_RECOMMENDED"
    INFEASIBLE = "INFEASIBLE"


class DeploymentMode(str, Enum):
    """Deployment patterns audited against the Mistral 5 Ecosystem Open-Weight License."""

    INTERNAL_RESEARCH_EVAL = "internal_research_eval"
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
        note="Official 4-shard MXFP4 routed experts + BF16 dense/attention (1x H100/H200).",
    ),
    "nano-gguf-ud-q4-k-xl": QuantizationProfile(
        quant_id="nano-gguf-ud-q4-k-xl",
        model_short_name="nemochonk-nano-95b",
        weight_gib=49.71,
        bits_per_weight_eff=4.28,
        measured_from_hf_blobs=True,
        recommended_for_gwaya_gate=True,
        note="unsloth 2-shard UD-Q4_K_XL (46.12 + 3.59 GiB); sweet spot for 64+ GiB RAM MoE offload.",
    ),
    "nano-gguf-ud-q3-k-xl": QuantizationProfile(
        quant_id="nano-gguf-ud-q3-k-xl",
        model_short_name="nemochonk-nano-95b",
        weight_gib=46.48,
        bits_per_weight_eff=4.00,
        measured_from_hf_blobs=True,
        recommended_for_gwaya_gate=True,
        note="unsloth UD-Q3_K_XL; still requires >= 64 GiB host RAM.",
    ),
    "nano-gguf-ud-iq2-xxs": QuantizationProfile(
        quant_id="nano-gguf-ud-iq2-xxs",
        model_short_name="nemochonk-nano-95b",
        weight_gib=24.92,
        bits_per_weight_eff=2.14,
        measured_from_hf_blobs=True,
        recommended_for_gwaya_gate=False,
        note="unsloth UD-IQ2_XXS; fits 32 GiB RAM only tightly, heavy 2-bit syntax/logic risk.",
    ),
    "flash-official-mxfp4": QuantizationProfile(
        quant_id="flash-official-mxfp4",
        model_short_name="nemochonk-flash-422b",
        weight_gib=240.53,
        bits_per_weight_eff=4.67,
        measured_from_hf_blobs=True,
        recommended_for_gwaya_gate=True,
        note="Official 13-shard MXFP4/BF16 (8xH100 / 4xH200 / 2xB200).",
    ),
    "flash-gguf-q4-est": QuantizationProfile(
        quant_id="flash-gguf-q4-est",
        model_short_name="nemochonk-flash-422b",
        weight_gib=220.0,
        bits_per_weight_eff=4.27,
        measured_from_hf_blobs=False,
        recommended_for_gwaya_gate=True,
        note="Estimated Q4 GGUF footprint (~220 GiB); requires >= 256 GiB DDR5 RAM or multi-GPU.",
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
) -> tuple[float, float]:
    """Conservative memory-bandwidth ceiling estimate (low, high) in tokens/sec (unmeasured analytical bound)."""
    active_gb = (model.active_params_b * quant.bits_per_weight_eff) / 8.0
    if full_gpu:
        bw = hw.gpu_bandwidth_gb_s
        return round((bw * 0.45) / active_gb, 1), round((bw * 0.70) / active_gb, 1)
    # Hybrid MoE offload: active routed experts (~85% of active weights) stream from host RAM
    cpu_active_gb = active_gb * 0.85
    bw = hw.ram_bandwidth_gb_s
    return round((bw * 0.45) / cpu_active_gb, 1), round((bw * 0.72) / cpu_active_gb, 1)


def evaluate_mistral5_placement(
    quant: QuantizationProfile,
    hw: HardwareProfile,
    *,
    context_tokens: int = 8_192,
    include_vision: bool = False,
) -> dict[str, Any]:
    """Evaluate exact fit of `(quant, hw)` respecting VRAM floor and host RAM reserves."""
    if len(JEPA_X_SPECIALIST_REGISTRY) != EXPECTED_SPECIALIST_COUNT:
        raise RuntimeError(
            f"JEPA_X_SPECIALIST_REGISTRY invariant violated: expected {EXPECTED_SPECIALIST_COUNT}"
        )
    model = MISTRAL5_MODELS[quant.model_short_name]
    usable_vram_mib = hw.vram_total_mib - hw.vram_reserve_floor_mib
    usable_ram_gib = hw.host_ram_gib - hw.ram_os_reserve_gib
    kv_info = compute_kv_and_state_mib(model, context_tokens=context_tokens, fp8_kv_cache=hw.native_fp8_fp4)
    vision_mib = (model.vision_mmproj_f16_gib * 1024.0) if include_vision else 0.0
    weight_mib = quant.weight_gib * 1024.0
    full_gpu_need_mib = weight_mib + kv_info["total_kv_plus_state_mib"] + vision_mib + 1_024.0

    # Check full-GPU fit first
    if full_gpu_need_mib <= usable_vram_mib:
        tok_lo, tok_hi = estimate_decode_tok_s_range(model, quant, hw, full_gpu=True)
        return {
            "profile_id": hw.profile_id,
            "model_id": model.model_id,
            "quant_id": quant.quant_id,
            "verdict": PlacementVerdict.FIT_FULL_GPU.value,
            "usable_vram_mib": usable_vram_mib,
            "required_gpu_mib": round(full_gpu_need_mib, 1),
            "required_cpu_ram_gib": 0.0,
            "usable_ram_gib": round(usable_ram_gib, 2),
            "kv_and_state": kv_info,
            "est_decode_tok_s_analytical_unmeasured": [tok_lo, tok_hi],
            "t4_floor_respected": True,
            "reason": "Fits entirely in usable GPU VRAM with headroom preserved.",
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
            "usable_vram_mib": usable_vram_mib,
            "required_gpu_mib": round(gpu_anchor_mib, 1),
            "required_cpu_ram_gib": round(routed_cpu_gib, 2),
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
        "usable_vram_mib": usable_vram_mib,
        "required_gpu_mib": round(gpu_anchor_mib, 1),
        "required_cpu_ram_gib": round(routed_cpu_gib, 2),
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
    if mode is DeploymentMode.INTERNAL_RESEARCH_EVAL:
        return {
            "mode": mode.value,
            "allowed": True,
            "requires_commercial_license": False,
            "clause": "Section 3(a) internal evaluation / Section 2 non-MaaS",
            "note": "Permitted free of charge for internal research, benchmarking, and fine-tuning (no third-party access).",
        }
    if mode is DeploymentMode.API_RELAY_TO_HOSTED_PROVIDER:
        return {
            "mode": mode.value,
            "allowed": True,
            "requires_commercial_license": False,
            "clause": "Section 2(b) mere relaying & Section 3(b) official products",
            "note": "Relaying escalation calls to Mistral API or OpenRouter is explicitly excluded from MaaS.",
        }
    if annual_revenue_usd > MISTRAL5_REVENUE_CAP_USD:
        return {
            "mode": mode.value,
            "allowed": False,
            "requires_commercial_license": True,
            "clause": "Section 2(ii) > $1B revenue cap",
            "note": "Organizations with > $1B consecutive 12-month revenue require a commercial Mistral agreement.",
        }
    if mode is DeploymentMode.EMBEDDED_HARNESS_PRODUCT:
        return {
            "mode": mode.value,
            "allowed": True,
            "requires_commercial_license": False,
            "clause": "Section 2(a) embedded end-user product/harness exception",
            "note": "Allowed when model is strictly embedded inside a specific harness (e.g. GWAYA verifier) without raw third-party API control.",
        }
    return {
        "mode": mode.value,
        "allowed": False,
        "requires_commercial_license": True,
        "clause": "Section 2(i) Model-as-a-Service restriction",
        "note": "REFUSED fail-closed: self-hosting Mistral 5 weights to offer raw third-party inference or fine-tuning APIs (e.g. public MaaS via hivemind-openrouter) requires a separate commercial Mistral license.",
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

    license_checks = [evaluate_mistral5_license_compliance(m) for m in DeploymentMode]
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
            "api_escalation_role": "NemoChonk-Flash-422B-A24B or Nano-95B via Mistral API / OpenRouter relay (0 MiB T4 VRAM, License §2(b) compliant) for escalated frontier tasks.",
            "maas_guardrail": "BLOCKED fail-closed on public self-hosted MaaS unless a commercial Mistral license is acquired.",
        },
    }
    blob = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    report["receipt_sha256"] = hashlib.sha256(blob).hexdigest()
    return report
