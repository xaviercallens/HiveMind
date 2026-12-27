# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Quantized GPU serving planner & HiveMind-optimized Senior Teacher adapter for Mistral 5 (NemoChonk).

Prepares capable GPU hosts (RTX 5090 32 GB + 128 GB RAM, Dual RTX 3090 48 GB, L40S 48 GB,
RTX PRO 6000 96 GB, GCP Spot H100 80 GB, DGX Spark 128 GB, and Spot 4xH200 for Flash-422B)
to serve `NemoChonk-Nano-95B-A7B-Preview` or `NemoChonk-Flash-422B-A24B-Preview` with
quantization, while integrating six existing HiveMind research optimizations:

  1. Tiered Cascade Escalation (`JuniorCompanionT4` / `Gwaya2JepaX2FirstLoop` -> Senior GPU):
     Drop-in `Mistral5SeniorAdapter` matching `FrontierStub.solve(task, reason)` so
     the T4 Junior (`qwen3.5:9b`, MET 7.5%) handles routine tasks at 0 Senior GPU cost.
  2. JEPA-X^2 Domain Pre-Routing & Adaptive `reasoning_effort` (`low` / `high` / `max`):
     Uses `resolve_jepa_x_inference_route` (preserving `len(JEPA_X_SPECIALIST_REGISTRY) == 11`)
     and optional trap uncertainty score to curb NemoChonk's documented overthinking cycles.
  3. GWAYA Fail-Closed Gate + 2-Turn Verifier-in-the-Loop Repair with `<think>` Stripping:
     Runs `run_gwaya_ast_audit` on every quantized candidate; on rejection, strips prior-turn
     reasoning traces (avoiding verbatim reasoning-copy loops) and builds a clean Turn-2 repair
     via `build_jepa_x_turn2_repair_messages` while escalating `reasoning_effort`.
  4. Compact Sparse-MQA KV Cache (FP8 active today; E8/A2 lattice `kv_lattice.py` pre-registered
     E11 experimental): `head_dim = 256` divides cleanly into `32 x E8` blocks and `128 x A2`
     RoPE planes, unlocking parallel batched GWAYA rollouts (`GW-H1`).
  5. Native Depth-3 MTP Speculative Decoding + Isometric Null-Space `ker(V_0)` E8 LoRA path
     (`nullspace_e8_codec.py`, Theorem T23) for future zero-forgetting domain adapters.
  6. E17 Good-View / Near-Miss DPO Distillation Harvesting (`build_gwaya_dpo_preference_pair`):
     Records SHA-256-deduplicated Senior-verified vs Junior-failed pairs under License §3(a)
     internal fine-tuning to distill gains back to T4 / RTX 2070 students.

100% stdlib/CPU at import time: zero torch, zero CUDA, zero T4 GPU usage, fail-closed Mistral 5
license gate (`SCIENTIFIC_RESEARCH_LOCAL_HARNESS` default, blocks unauthorized public MaaS).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import re
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request

from hivemind.jepa.gwaya_jepa_x2_bridge import (
    build_gwaya_dpo_preference_pair,
    run_gwaya_ast_audit,
)
from hivemind.jepa.jepa_x_specialist_router import (
    JEPA_X_SPECIALIST_REGISTRY,
    build_jepa_x_turn2_repair_messages,
    resolve_jepa_x_inference_route,
)
from hivemind.jepa.mistral5_feasibility import (
    EXPECTED_SPECIALIST_COUNT,
    MISTRAL5_MODELS,
    MISTRAL5_QUANT_PROFILES,
    DeploymentMode,
    compute_kv_and_state_mib,
    evaluate_mistral5_license_compliance,
)

MISTRAL5_GPU_PLAN_SCHEMA: str = "hivemind.mistral5_nemochonk.gpu_serving_plan.v1"
VALID_REASONING_EFFORTS: tuple[str, ...] = ("low", "high", "max")
HIGH_EFFORT_DOMAINS: frozenset[str] = frozenset({"lean4", "quantum", "security", "rust_verus"})
OFFICIAL_SAMPLING_DEFAULTS: dict[str, float] = {
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
}
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class CapableGpuEnvironment:
    """Verified GPU server / workstation envelope capable of serving quantized Mistral 5."""

    env_id: str
    label: str
    model_short_name: str
    quant_id: str
    engine: str  # "vllm-mistral" | "llama-server"
    gpu_count: int
    vram_per_gpu_gib: float
    host_ram_gib: float
    sm_arch: str
    native_fp8_fp4: bool
    supports_mtp_speculative: bool
    uses_cpu_moe_offload: bool
    cloud_spot_required: bool
    default_context_tokens: int
    recommended_kv_codec: str  # "fp8" | "q8_0" | "fp16"
    hf_source_repo: str
    gguf_file_hint: str
    notes: str


CAPABLE_GPU_ENVIRONMENTS: dict[str, CapableGpuEnvironment] = {
    "rtx5090-32gb-128gb-hybrid": CapableGpuEnvironment(
        env_id="rtx5090-32gb-128gb-hybrid",
        label="1x NVIDIA RTX 5090 (32 GB, SM 12.0) + 128 GiB DDR5 (Hybrid MoE Offload)",
        model_short_name="nemochonk-nano-95b",
        quant_id="nano-gguf-ud-q4-k-xl",
        engine="llama-server",
        gpu_count=1,
        vram_per_gpu_gib=32.0,
        host_ram_gib=128.0,
        sm_arch="SM 12.0 (Blackwell)",
        native_fp8_fp4=True,
        supports_mtp_speculative=False,
        uses_cpu_moe_offload=True,
        cloud_spot_required=False,
        default_context_tokens=32_768,
        recommended_kv_codec="q8_0",
        hf_source_repo="unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        gguf_file_hint="UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
        notes="Zero-GCP-cost volunteer/local workstation: dense/attention/KV + hot experts in 32 GB VRAM, remaining Q4 experts in DDR5.",
    ),
    "dual-rtx3090-48gb": CapableGpuEnvironment(
        env_id="dual-rtx3090-48gb",
        label="2x NVIDIA RTX 3090 (48 GB total VRAM, SM 8.6) + 64 GiB RAM",
        model_short_name="nemochonk-nano-95b",
        quant_id="nano-gguf-ud-q2-k-xl",
        engine="llama-server",
        gpu_count=2,
        vram_per_gpu_gib=24.0,
        host_ram_gib=64.0,
        sm_arch="SM 8.6 (Ampere)",
        native_fp8_fp4=False,
        supports_mtp_speculative=False,
        uses_cpu_moe_offload=False,
        cloud_spot_required=False,
        default_context_tokens=32_768,
        recommended_kv_codec="q8_0",
        hf_source_repo="unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        gguf_file_hint="UD-Q2_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf",
        notes="Fully VRAM-resident dual-3090 build (35.69 GiB weights + ~10 GiB headroom for parallel GWAYA rollouts); UD-Q4_K_XL also fits via --cpu-moe.",
    ),
    "l40s-48gb-single": CapableGpuEnvironment(
        env_id="l40s-48gb-single",
        label="1x NVIDIA L40S (48 GB, SM 8.9 Ada, Spot/Volunteer)",
        model_short_name="nemochonk-nano-95b",
        quant_id="nano-gguf-ud-q2-k-xl",
        engine="llama-server",
        gpu_count=1,
        vram_per_gpu_gib=48.0,
        host_ram_gib=64.0,
        sm_arch="SM 8.9 (Ada Lovelace)",
        native_fp8_fp4=True,
        supports_mtp_speculative=False,
        uses_cpu_moe_offload=False,
        cloud_spot_required=True,
        default_context_tokens=32_768,
        recommended_kv_codec="q8_0",
        hf_source_repo="unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        gguf_file_hint="UD-Q2_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf",
        notes="Single 48 GB FP8-capable datacenter GPU (Spot only); leaves ~11 GiB VRAM for batched GWAYA rollouts + optional Vision projector.",
    ),
    "rtx-pro-6000-96gb": CapableGpuEnvironment(
        env_id="rtx-pro-6000-96gb",
        label="1x NVIDIA RTX PRO 6000 Blackwell (96 GB, SM 12.0)",
        model_short_name="nemochonk-nano-95b",
        quant_id="nano-official-mxfp4",
        engine="vllm-mistral",
        gpu_count=1,
        vram_per_gpu_gib=96.0,
        host_ram_gib=128.0,
        sm_arch="SM 12.0 (Blackwell)",
        native_fp8_fp4=True,
        supports_mtp_speculative=True,
        uses_cpu_moe_offload=False,
        cloud_spot_required=False,
        default_context_tokens=65_536,
        recommended_kv_codec="fp8",
        hf_source_repo="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        gguf_file_hint="",
        notes="Optimal single-GPU on-prem box: official MXFP4 (58.94 GiB), native depth-3 MTP speculative decoding, FP8 KV, Vision + huge parallel GWAYA batch.",
    ),
    "h100-80gb-spot": CapableGpuEnvironment(
        env_id="h100-80gb-spot",
        label="1x NVIDIA H100 SXM/PCIe (80 GB, SM 9.0, Ephemeral Spot Only)",
        model_short_name="nemochonk-nano-95b",
        quant_id="nano-official-mxfp4",
        engine="vllm-mistral",
        gpu_count=1,
        vram_per_gpu_gib=80.0,
        host_ram_gib=128.0,
        sm_arch="SM 9.0 (Hopper)",
        native_fp8_fp4=True,
        supports_mtp_speculative=True,
        uses_cpu_moe_offload=False,
        cloud_spot_required=True,
        default_context_tokens=32_768,
        recommended_kv_codec="fp8",
        hf_source_repo="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        gguf_file_hint="",
        notes="Official Mistral vLLM reference target; AGENTS.md Spot-only burst (auto-stop after idle window, zero persistent cloud daemon).",
    ),
    "dgx-spark-128gb": CapableGpuEnvironment(
        env_id="dgx-spark-128gb",
        label="1x NVIDIA DGX Spark GB10 (128 GiB Unified Memory)",
        model_short_name="nemochonk-nano-95b",
        quant_id="nano-gguf-ud-q4-k-xl",
        engine="llama-server",
        gpu_count=1,
        vram_per_gpu_gib=128.0,
        host_ram_gib=128.0,
        sm_arch="GB10 (Blackwell Unified)",
        native_fp8_fp4=True,
        supports_mtp_speculative=False,
        uses_cpu_moe_offload=False,
        cloud_spot_required=False,
        default_context_tokens=65_536,
        recommended_kv_codec="q8_0",
        hf_source_repo="unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        gguf_file_hint="UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
        notes="Desktop unified-memory appliance: holds UD-Q4_K_XL (49.71 GiB) with >60 GiB headroom for long context and batched scientific verification.",
    ),
    "cluster-4xh200-flash-spot": CapableGpuEnvironment(
        env_id="cluster-4xh200-flash-spot",
        label="4x NVIDIA H200 (564 GB VRAM, SM 9.0, Ephemeral Spot Batch)",
        model_short_name="nemochonk-flash-422b",
        quant_id="flash-official-mxfp4",
        engine="vllm-mistral",
        gpu_count=4,
        vram_per_gpu_gib=141.0,
        host_ram_gib=512.0,
        sm_arch="SM 9.0 (Hopper)",
        native_fp8_fp4=True,
        supports_mtp_speculative=True,
        uses_cpu_moe_offload=False,
        cloud_spot_required=True,
        default_context_tokens=32_768,
        recommended_kv_codec="fp8",
        hf_source_repo="mistralai/NemoChonk-Flash-422B-A24B-Preview",
        gguf_file_hint="",
        notes="Frontier Flash-422B (240.53 GiB MXFP4) ephemeral Spot batch teacher (TP=4, MTP depth=3, FP8 KV) for offline E17 Good-View synthesis.",
    ),
}


def compute_kv_codec_comparison_mib(
    model_short_name: str,
    *,
    context_tokens: int = 32_768,
    e8_bits_per_dim: float = 3.5,
) -> dict[str, Any]:
    """Compare FP16, FP8/Q8_0 (active), and experimental HiveMind E8/A2 lattice KV footprints (HM-S10-05 / E11)."""
    if e8_bits_per_dim <= 0.0 or e8_bits_per_dim > 16.0:
        raise ValueError(f"e8_bits_per_dim must be in (0, 16], got {e8_bits_per_dim}")
    model = MISTRAL5_MODELS[model_short_name]
    fp16 = compute_kv_and_state_mib(model, context_tokens=context_tokens, fp8_kv_cache=False)
    fp8 = compute_kv_and_state_mib(model, context_tokens=context_tokens, fp8_kv_cache=True)
    # head_dim=256 divides evenly into 32 E8 blocks (dim=8) and 128 A2 RoPE pairs (dim=2)
    e8_blocks_per_head = model.head_dim // 8
    a2_rope_pairs_per_head = model.head_dim // 2
    e8_kv_mib = round(fp16["kv_cache_mib"] * (e8_bits_per_dim / 16.0), 2)
    e8_total_mib = round(e8_kv_mib + float(model.gdp_recurrent_state_mib), 2)
    return {
        "model_id": model.model_id,
        "context_tokens": context_tokens,
        "head_dim": model.head_dim,
        "e8_blocks_per_head": e8_blocks_per_head,
        "a2_rope_pairs_per_head": a2_rope_pairs_per_head,
        "fp16_kv_plus_state_mib": fp16["total_kv_plus_state_mib"],
        "fp8_q8_kv_plus_state_mib": fp8["total_kv_plus_state_mib"],
        "hivemind_e8_lattice_experimental_kv_mib": e8_kv_mib,
        "hivemind_e8_lattice_experimental_total_mib": e8_total_mib,
        "e8_bits_per_dim_assumed": e8_bits_per_dim,
        "e8_nsm_gain_db_over_scalar_z": 0.65,
        "e8_status": "experimental_pending_E11_do_not_enable_by_default",
    }


def select_adaptive_reasoning_effort(
    *,
    escalation_reason: str,
    domain: str,
    trap_score: float = 0.0,
    turn: int = 1,
) -> dict[str, Any]:
    """JEPA-X^2 / GWAYA adaptive controller for NemoChonk `reasoning_effort` (`low` / `high` / `max`).

    Mitigates NemoChonk's documented overthinking cycles by spending `max` tokens only on Turn-2
    deterministic verifier repairs or high epistemic trap risk (`trap_score >= 0.70`).
    """
    if turn < 1:
        raise ValueError("turn must be >= 1")
    if not (0.0 <= trap_score <= 1.0):
        raise ValueError("trap_score must be in [0.0, 1.0]")
    dom = (domain or "").strip().lower()
    reason_l = (escalation_reason or "").strip().lower()

    if turn >= 2 or trap_score >= 0.70:
        effort = "max"
        max_tokens = 8_192
        why = "Turn-2 deterministic repair or high epistemic trap score (>= 0.70)."
    elif dom in HIGH_EFFORT_DOMAINS or "judge_veto" in reason_l or trap_score >= 0.40:
        effort = "high"
        max_tokens = 4_096
        why = f"High-rigor domain ({dom or 'unknown'}) or JEPA judge veto requires high reasoning budget."
    else:
        effort = "low"
        max_tokens = 2_048
        why = "Standard first-turn escalation; low reasoning effort curbs overthinking latency."
    return {
        "reasoning_effort": effort,
        "max_tokens": max_tokens,
        "sampling": dict(OFFICIAL_SAMPLING_DEFAULTS),
        "rationale": why,
    }


def strip_reasoning_trace(text: str) -> str:
    """Remove `<think>...</think>` blocks before Turn-2 repair to prevent verbatim reasoning-copy loops."""
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def extract_code_candidate(text: str) -> str:
    """Extract the last fenced code block from a cleaned response, or fall back to stripped text."""
    cleaned = strip_reasoning_trace(text)
    matches = _CODE_FENCE_RE.findall(cleaned)
    if matches:
        return matches[-1].strip()
    return cleaned


def build_gpu_launch_command(
    env: CapableGpuEnvironment,
    *,
    context_tokens: int,
    bind_host: str = "127.0.0.1",
    port: int = 8099,
    enable_mtp: bool = True,
    enable_vision: bool = False,
    parallel_slots: int = 4,
    model_dir: str = "/models/mistral5",
) -> list[str]:
    """Generate an exact, shell-safe argv launch command for `vllm` or `llama-server`."""
    if env.engine == "vllm-mistral":
        cmd = [
            "vllm",
            "serve",
            env.hf_source_repo,
            "--host",
            bind_host,
            "--port",
            str(port),
            "--tokenizer-mode",
            "mistral",
            "--config-format",
            "mistral",
            "--load-format",
            "mistral",
            "--reasoning-parser",
            "mistral",
            "--tool-call-parser",
            "mistral",
            "--enable-auto-tool-choice",
            "--kv-cache-dtype",
            "fp8" if env.native_fp8_fp4 else "auto",
            "--max-model-len",
            str(context_tokens),
            "--max-num-seqs",
            str(max(1, parallel_slots)),
            "--gpu-memory-utilization",
            "0.90",
            "--enable-prefix-caching",
        ]
        if env.gpu_count > 1:
            cmd.extend(["--tensor-parallel-size", str(env.gpu_count)])
        if enable_mtp and env.supports_mtp_speculative:
            cmd.extend(
                [
                    "--speculative-config",
                    json.dumps({"method": "mtp", "num_speculative_tokens": 3}, separators=(",", ":")),
                ]
            )
        if not enable_vision:
            cmd.extend(["--limit-mm-per-prompt", json.dumps({"image": 0}, separators=(",", ":"))])
        return cmd

    model_path = f"{model_dir.rstrip('/')}/{env.gguf_file_hint}"
    cmd = [
        "llama-server",
        "-m",
        model_path,
        "--host",
        bind_host,
        "--port",
        str(port),
        "--n-gpu-layers",
        "99",
        "--ctx-size",
        str(context_tokens),
        "--parallel",
        str(max(1, parallel_slots)),
        "--cache-type-k",
        env.recommended_kv_codec,
        "--cache-type-v",
        env.recommended_kv_codec,
        "--flash-attn",
        "on",
        "--jinja",
    ]
    if env.uses_cpu_moe_offload:
        cmd.extend(["-ot", ".ffn_.*_exps.=CPU"])
    if env.gpu_count > 1:
        split = ",".join("1" for _ in range(env.gpu_count))
        cmd.extend(["--tensor-split", split])
    if enable_vision:
        cmd.extend(["--mmproj", f"{model_dir.rstrip('/')}/mmproj-F16.gguf"])
    return cmd


def compute_gpu_serving_plan(
    env_id: str,
    *,
    context_tokens: int | None = None,
    deployment_mode: DeploymentMode = DeploymentMode.SCIENTIFIC_RESEARCH_LOCAL_HARNESS,
    annual_revenue_usd: int = 0,
    has_commercial_license: bool = False,
    expose_raw_third_party_api: bool = False,
    bind_host: str = "127.0.0.1",
    port: int = 8099,
    enable_mtp: bool = True,
    enable_vision: bool = False,
    idle_shutdown_minutes: int = 15,
) -> dict[str, Any]:
    """Produce a license-gated, HiveMind-optimized serving plan for one capable GPU environment."""
    if len(JEPA_X_SPECIALIST_REGISTRY) != EXPECTED_SPECIALIST_COUNT:
        raise RuntimeError(
            f"JEPA_X_SPECIALIST_REGISTRY invariant violated: expected {EXPECTED_SPECIALIST_COUNT}"
        )
    if env_id not in CAPABLE_GPU_ENVIRONMENTS:
        raise KeyError(f"Unknown GPU environment '{env_id}'. Valid: {sorted(CAPABLE_GPU_ENVIRONMENTS)}")

    license_verdict = evaluate_mistral5_license_compliance(
        deployment_mode,
        annual_revenue_usd=annual_revenue_usd,
        has_commercial_license=has_commercial_license,
        expose_raw_third_party_api=expose_raw_third_party_api,
    )
    if not license_verdict["allowed"]:
        raise PermissionError(
            f"Mistral 5 deployment refused fail-closed ({license_verdict['clause']}): {license_verdict['note']}"
        )

    env = CAPABLE_GPU_ENVIRONMENTS[env_id]
    model = MISTRAL5_MODELS[env.model_short_name]
    quant = MISTRAL5_QUANT_PROFILES[env.quant_id]
    ctx = int(context_tokens if context_tokens is not None else env.default_context_tokens)
    kv_cmp = compute_kv_codec_comparison_mib(env.model_short_name, context_tokens=ctx)

    total_vram_gib = env.gpu_count * env.vram_per_gpu_gib
    vision_gib = model.vision_mmproj_f16_gib if enable_vision else 0.0
    if env.uses_cpu_moe_offload:
        gpu_weights_gib = round(model.non_expert_gpu_anchor_mib / 1024.0, 2)
        cpu_experts_gib = round(max(0.0, quant.weight_gib - gpu_weights_gib), 2)
    else:
        gpu_weights_gib = quant.weight_gib
        cpu_experts_gib = 0.0

    # Reserve 10% GPU memory + 1.5 GiB CUDA/Metal activation buffer
    usable_vram_gib = round((total_vram_gib * 0.90) - 1.5, 2)
    free_for_kv_and_batch_gib = round(max(0.0, usable_vram_gib - gpu_weights_gib - vision_gib), 2)
    kv_per_seq_gib = kv_cmp["fp8_q8_kv_plus_state_mib"] / 1024.0
    # Cap practical parallel GWAYA batch rollouts at 16 to bound compute latency
    max_parallel_rollouts = min(16, max(1, int(free_for_kv_and_batch_gib // max(0.25, kv_per_seq_gib))))

    argv = build_gpu_launch_command(
        env,
        context_tokens=ctx,
        bind_host=bind_host,
        port=port,
        enable_mtp=enable_mtp,
        enable_vision=enable_vision,
        parallel_slots=min(8, max_parallel_rollouts),
    )

    return {
        "env": asdict(env),
        "model_id": model.model_id,
        "quant_id": quant.quant_id,
        "quant_weight_gib": quant.weight_gib,
        "bits_per_weight_eff": quant.bits_per_weight_eff,
        "context_tokens": ctx,
        "license_verdict": license_verdict,
        "memory_budget": {
            "total_vram_gib": total_vram_gib,
            "usable_vram_gib": usable_vram_gib,
            "gpu_weights_gib": gpu_weights_gib,
            "cpu_offloaded_experts_gib": cpu_experts_gib,
            "vision_mmproj_gib": round(vision_gib, 2),
            "free_for_kv_and_rollouts_gib": free_for_kv_and_batch_gib,
            "max_parallel_gwaya_rollouts": max_parallel_rollouts,
        },
        "kv_codec_comparison": kv_cmp,
        "hivemind_optimizations": {
            "opt1_junior_senior_cascade": {
                "module": "hivemind.jepa.gwaya2_jepax2_first_loop",
                "effect": "Tier-1 T4 Junior (qwen3.5:9b, MET 7.5%) filters ~35-65% routine tasks before calling Senior GPU.",
            },
            "opt2_jepa_x2_adaptive_reasoning_effort": {
                "module": "hivemind.jepa.jepa_x_specialist_router",
                "effect": "Routes domain (11-specialist registry untouched) and sets low/high/max reasoning_effort to avoid thinking loops.",
            },
            "opt3_gwaya_2turn_repair_and_think_strip": {
                "module": "hivemind.jepa.gwaya_jepa_x2_bridge",
                "effect": "Fail-closed AST ZeroStubAudit on every quantized output + Turn-2 repair with <think> stripping.",
            },
            "opt4_fp8_and_e8_a2_kv_compression": {
                "module": "hivemind.compress.kv_lattice",
                "active_today": env.recommended_kv_codec,
                "experimental_e11": f"head_dim=256 -> {kv_cmp['e8_blocks_per_head']} exact E8 blocks / {kv_cmp['a2_rope_pairs_per_head']} A2 RoPE pairs (+0.65 dB NSM).",
            },
            "opt5_mtp_speculative_and_ker_v0_e8_lora": {
                "module": "hivemind.jepa.nullspace_e8_codec",
                "mtp_enabled": bool(enable_mtp and env.supports_mtp_speculative),
                "nullspace_lora_ready": "Isometric ker(V_0) E8 LoRA (Theorem T23, ||delta*V_0^T||_F < 1e-12, ~10-13x wire compression) for future domain adapters.",
            },
            "opt6_e17_goodview_nearmiss_dpo_harvest": {
                "module": "hivemind.jepa.nearmiss_dpo_objective",
                "effect": "Harvests SHA-256-deduplicated Senior-VERIFIED vs Junior-failed pairs (License §3a) to distill back to T4/RTX students.",
            },
        },
        "gcp_cost_governance": {
            "t4_gpu_used_mib": 0,
            "cloud_spot_required": env.cloud_spot_required,
            "idle_shutdown_minutes": idle_shutdown_minutes if env.cloud_spot_required else 0,
            "bind_host": bind_host,
        },
        "launch_argv": argv,
        "launch_command_preview": " ".join(argv),
    }


def build_all_gpu_serving_plans(
    *,
    deployment_mode: DeploymentMode = DeploymentMode.SCIENTIFIC_RESEARCH_LOCAL_HARNESS,
) -> dict[str, Any]:
    """Generate the SHA-256-sealed CPU master plan covering all capable quantized GPU environments."""
    plans = {
        env_id: compute_gpu_serving_plan(env_id, deployment_mode=deployment_mode)
        for env_id in CAPABLE_GPU_ENVIRONMENTS
    }
    report: dict[str, Any] = {
        "schema": MISTRAL5_GPU_PLAN_SCHEMA,
        "mode": "cpu_preparation_only_zero_t4_used",
        "t4_gpu_used_mib": 0,
        "specialist_registry_count": len(JEPA_X_SPECIALIST_REGISTRY),
        "default_deployment_mode": deployment_mode.value,
        "environments_count": len(plans),
        "plans": plans,
    }
    blob = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    report["receipt_sha256"] = hashlib.sha256(blob).hexdigest()
    return report


@dataclass
class Mistral5SeniorAdapter:
    """Drop-in HiveMind-optimized Senior Teacher adapter matching `FrontierStub.solve(task, reason)`.

    Can be plugged directly into `RealBackend(frontier=Mistral5SeniorAdapter(...))`
    once a capable quantized GPU server (`vllm serve` or `llama-server`) is running.
    """

    endpoint_url: str = "http://127.0.0.1:8099/v1/chat/completions"
    model_name: str = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    deployment_mode: DeploymentMode = DeploymentMode.SCIENTIFIC_RESEARCH_LOCAL_HARNESS
    annual_revenue_usd: int = 0
    has_commercial_license: bool = False
    expose_raw_third_party_api: bool = False
    max_turns: int = 2
    timeout_s: float = 180.0
    transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    oracle_verifier: Callable[[Mapping[str, Any], str], tuple[bool, str]] | None = None
    records: list[dict[str, Any]] = field(default_factory=list)
    harvested_dpo_pairs: list[dict[str, Any]] = field(default_factory=list)
    _seen_pair_hashes: set[str] = field(default_factory=set, repr=False)

    def __post_init__(self) -> None:
        verdict = evaluate_mistral5_license_compliance(
            self.deployment_mode,
            annual_revenue_usd=self.annual_revenue_usd,
            has_commercial_license=self.has_commercial_license,
            expose_raw_third_party_api=self.expose_raw_third_party_api,
        )
        if not verdict["allowed"]:
            raise PermissionError(
                f"Mistral5SeniorAdapter refused fail-closed ({verdict['clause']}): {verdict['note']}"
            )
        if self.max_turns < 1 or self.max_turns > 3:
            raise ValueError("max_turns must be in [1, 3]")

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.transport is not None:
            return self.transport(payload)
        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _extract_content(response: Mapping[str, Any]) -> str:
        choices = response.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "")

    def solve(
        self,
        task: Mapping[str, Any],
        reason: str,
        *,
        trap_score: float = 0.0,
    ) -> dict[str, Any]:
        """Solve one escalated task using JEPA-X^2 routing, adaptive reasoning_effort, and 2-turn GWAYA repair."""
        task_id = str(task.get("task_id") or "unknown")
        prompt = str(task.get("prompt") or task.get("request") or "").strip()
        language = str(task.get("language") or "python").strip().lower()
        route = resolve_jepa_x_inference_route("hivemind/jepa-x-swarm-v2", prompt) if prompt else {"domain": "python"}
        domain = str(task.get("domain") or route.get("domain") or "python")

        turns_trace: list[dict[str, Any]] = []
        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
        verified = False
        final_code = ""
        last_violations: list[str] = []

        for turn in range(1, self.max_turns + 1):
            ctrl = select_adaptive_reasoning_effort(
                escalation_reason=reason,
                domain=domain,
                trap_score=trap_score,
                turn=turn,
            )
            payload: dict[str, Any] = {
                "model": self.model_name,
                "messages": messages,
                "reasoning_effort": ctrl["reasoning_effort"],
                "max_tokens": ctrl["max_tokens"],
                "temperature": ctrl["sampling"]["temperature"],
                "top_p": ctrl["sampling"]["top_p"],
                "min_p": ctrl["sampling"]["min_p"],
            }
            try:
                raw_resp = self._post_chat(payload)
                raw_text = self._extract_content(raw_resp)
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_violations = [f"senior_transport_error: {type(exc).__name__}: {exc}"]
                turns_trace.append({"turn": turn, "reasoning_effort": ctrl["reasoning_effort"], "error": last_violations[0]})
                break

            candidate = extract_code_candidate(raw_text)
            ast_ok, violations = run_gwaya_ast_audit(candidate, language)
            oracle_ok = True
            oracle_diag = ""
            if ast_ok and self.oracle_verifier is not None:
                oracle_ok, oracle_diag = self.oracle_verifier(task, candidate)
                if not oracle_ok:
                    violations = list(violations) + [oracle_diag or "Deterministic domain oracle rejected candidate."]

            turns_trace.append(
                {
                    "turn": turn,
                    "reasoning_effort": ctrl["reasoning_effort"],
                    "ast_ok": ast_ok,
                    "oracle_ok": oracle_ok,
                    "violations": violations,
                }
            )
            final_code = candidate
            last_violations = violations
            if ast_ok and oracle_ok:
                verified = True
                break
            if turn < self.max_turns and prompt:
                diag = "; ".join(violations) or "GWAYA deterministic verifier rejected candidate."
                # Strip <think> trace before feeding Turn-1 candidate back into Turn-2 repair
                repair_bundle = build_jepa_x_turn2_repair_messages(
                    prompt,
                    candidate or "# empty output",
                    diag,
                )
                messages = list(repair_bundle["messages"])

        harvested = False
        junior_code = str(task.get("junior_code") or "").strip()
        if verified and junior_code and final_code and junior_code != final_code:
            try:
                pair = build_gwaya_dpo_preference_pair(
                    prompt=prompt,
                    accepted_code=final_code,
                    rejected_code=junior_code,
                    language=language,
                    expected_signature=task.get("expected_signature"),
                    accepted_oracle_passed=True,
                    rejected_oracle_passed=False,
                )
            except ValueError:
                pair = None
            if pair is not None and pair["pair_sha256"] not in self._seen_pair_hashes:
                self._seen_pair_hashes.add(pair["pair_sha256"])
                pair["task_id"] = task_id
                pair["escalation_reason"] = reason
                pair["license_clause"] = "Section 3(a) internal scientific research fine-tuning"
                self.harvested_dpo_pairs.append(pair)
                harvested = True

        rec = {
            "task_id": task_id,
            "reason": reason,
            "domain": domain,
            "frontier_called": True,
            "model": self.model_name,
            "gwaya_ast_verified": verified,
            "turns_used": len(turns_trace),
            "turns": turns_trace,
            "violations": last_violations,
            "code": final_code if verified else "",
            "dpo_pair_harvested": harvested,
            "deployment_mode": self.deployment_mode.value,
            "t": time.time(),
        }
        self.records.append(rec)
        return rec
