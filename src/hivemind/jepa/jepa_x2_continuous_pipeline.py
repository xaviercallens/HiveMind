# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X^2 Continuous 6-Stage GPU-Training / CPU-Inference Pipeline Orchestrator.

Codifies the realistic, step-by-step continuous improvement loop across the 6 ordered
JEPA-X^2 domains while warm-starting strictly from already-trained checkpoints produced in
previous HiveMind campaigns (never training from scratch):

  Stage 1: Lean 4  (`lean4`)      — warm-start `jepa_leanlm_run8d_7b_p0_kernel_grpo.pt` / `run8f`
  Stage 2: Python  (`python`)     — warm-start `jepa_security_v2_7b_p0.pt` / `jepa_seclm_15b_p0.pt`
  Stage 3: Rust    (`rust_verus`) — warm-start `jepa_rust_verus_v2_7b_p0.pt` / `jepa_rustlm_15b_p0.pt`
  Stage 4: Bio     (`bio`)        — warm-start `jepa_bio_v2_7b_p0.pt` / `jepa_biolm_15b_p0.pt`
  Stage 5: Physics (`phys`)       — warm-start `jepa_phys_v2_7b_p0.pt` / `jepa_physlm_15b_p0.pt`
  Stage 6: Quantum (`quantum`)    — warm-start `jepa_quantum_v2_7b_p0.pt` / `jepa_quantumlm_15b_p0.pt`

Governance invariants enforced in code:
  - **GPU for Training Only**: Ephemeral self-destructing GCP Spot GPUs (T4 `~$0.14/hr` or
    L4 `~$0.28/hr`, `--max-run-duration <= 6h`, auto-delete on EXIT) or free local RTX 2070 /
    polite T4 window (`>= 4,300 MiB` free VRAM, never touching `/opt/hivemind/t4/`). Zero
    On-Demand Cloud TPUs. Monthly GCP ceiling strictly `<= $150.00 USD`.
  - **CPU for Inference Always**: `CUDA_VISIBLE_DEVICES=""`, Ollama GGUF `num_gpu=0`
    (`Q4_K_M` / `Q8_0`), `0 MiB` GPU VRAM steady state, deterministic compiler/solver oracles.
  - **Monotonic 5-Gate Promotion Ratchet**: No checkpoint is promoted unless all 5 gates pass
    (`||BAV_0^T|| < 1e-5`, Dual-Prose NLL drift `<= +0.005`, `RankMe >= 85.0`, 5-seed
    validation-selected mean gain with `>= 12` validation tasks and zero train/test overlap,
    and CPU zero-VRAM oracle verification).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

from hivemind.jepa.jepa_x_specialist_router import DEFAULT_JEPA_CKPT_DIR

JEPA_X2_CONTINUOUS_SCHEMA: str = "hivemind.jepa_x2.continuous_campaign_plan/1"
CANONICAL_STAGE_ORDER: tuple[str, ...] = (
    "lean4",
    "python",
    "rust_verus",
    "bio",
    "phys",
    "quantum",
)

MONTHLY_GCP_BUDGET_USD: float = 150.0
MIN_LOCAL_T4_FREE_VRAM_MIB: int = 4300
PROTECTED_T4_DIR: str = "/opt/hivemind/t4/"
MAX_SPOT_RUN_HOURS: int = 6

SPOT_GPU_PROFILES: dict[str, dict[str, Any]] = {
    "t4": {
        "machine_type": "n1-standard-4",
        "accelerator": "nvidia-tesla-t4",
        "zone": "us-east4-b",
        "est_hourly_usd": 0.14,
        "amp_policy": "float16_fp32_master",
        "provisioning_model": "SPOT",
    },
    "l4": {
        "machine_type": "g2-standard-4",
        "accelerator": "nvidia-l4",
        "zone": "us-central1-a",
        "est_hourly_usd": 0.28,
        "amp_policy": "bfloat16_fp32_master",
        "provisioning_model": "SPOT",
    },
    "local_rtx2070": {
        "machine_type": "volunteer-rtx2070-8gb",
        "accelerator": "nvidia-rtx-2070",
        "zone": "local-lan",
        "est_hourly_usd": 0.0,
        "amp_policy": "float16_fp32_master",
        "provisioning_model": "LOCAL_FREE",
    },
}


@dataclass(frozen=True)
class CampaignStageSpec:
    """Immutable specification for one ordered stage of the JEPA-X^2 continuous loop."""

    stage_index: int
    domain_key: str
    display_name: str
    adapter_id: str
    hf_repo_id: str
    warmstart_ckpt_7b: str
    warmstart_ckpt_15b: str
    fallback_ckpt_7b: str
    cpu_ollama_tag: str
    cpu_gguf_quant: str
    baseline_score_pct: float
    baseline_audit_note: str
    gate1_milestone_pct: float
    production_target_pct: float
    min_eval_seeds: int
    min_validation_tasks: int
    gpu_train_max_hours: int
    recommended_gpu_scale: str
    training_driver_script: str
    cpu_oracle_script: str
    required_cpu_tools: tuple[str, ...]
    local_public_repos: tuple[str, ...]
    documented_gaps: tuple[str, ...]


JEPA_X2_STAGE_SPECS: dict[str, CampaignStageSpec] = {
    "lean4": CampaignStageSpec(
        stage_index=1,
        domain_key="lean4",
        display_name="Stage 1 — Lean 4 Prover & Dedup Trap v3 (JEPA-LeanLM v3 -> v4)",
        adapter_id="lean4_prover_p0",
        hf_repo_id="callensxavier/jepa-leanlm-v3",
        warmstart_ckpt_7b="jepa_leanlm_run8d_7b_p0_kernel_grpo.pt",
        warmstart_ckpt_15b="jepa_leanlm_run8f_15b_uniformity_dual_p0.pt",
        fallback_ckpt_7b="jepa_leanlm_run8c_7b_nf4_unified_dual_p0.pt",
        cpu_ollama_tag="jepa-leanlm:v2",
        cpu_gguf_quant="Q8_0",
        baseline_score_pct=69.68,
        baseline_audit_note=(
            "30/30 HiveMindSpec T1-T30 (0 sorry); MiniF2F-Test 3.00x Base; Trap v3 AUROC "
            "0.6085 (v2 encoder) -> 0.6968 (CPU prep on 245 dedup repo theorems)."
        ),
        gate1_milestone_pct=80.0,
        production_target_pct=90.0,
        min_eval_seeds=5,
        min_validation_tasks=37,
        gpu_train_max_hours=3,
        recommended_gpu_scale="7b",
        training_driver_script="scripts/jepa_x_v2_autonomous_improvement_loop.py",
        cpu_oracle_script="scripts/benchmark_lean_trap_v3.py",
        required_cpu_tools=("python3",),
        local_public_repos=(
            "HiveMind/lean4",
            "triangular-universal-optimality-lean",
            "SocrateAI-Scientific-DualScaleSimulator",
        ),
        documented_gaps=(
            "Close Run 6F/v2 split overlap by filtering assign_deterministic_split != 'train'",
            "Lift Trap v3 lemma_subst AUROC from 0.563 toward >= 0.80 with Run 8F warm-start",
        ),
    ),
    "python": CampaignStageSpec(
        stage_index=2,
        domain_key="python",
        display_name="Stage 2 — Python Engineering & Secure Patching (JEPA-SecLM / PyLM v2 -> X^2)",
        adapter_id="seclm_asan_patcher_p0",
        hf_repo_id="callensxavier/jepa-seclm-v1",
        warmstart_ckpt_7b="jepa_security_v2_7b_p0.pt",
        warmstart_ckpt_15b="jepa_seclm_15b_p0.pt",
        fallback_ckpt_7b="jepa_seclm_7b_nf4_p0.pt",
        cpu_ollama_tag="hivemind-jepa-seclm:v2",
        cpu_gguf_quant="Q4_K_M",
        baseline_score_pct=81.8,
        baseline_audit_note=(
            "Dedup CVE Reviewer AUROC 0.9257 (Run 7C: 0.9671); Lesson-I4 Patcher Pass@8 "
            "75.0% (6/8, 3.00x Base); gap on Python XML XXE (cwe611) & bounded C concat (cwe787)."
        ),
        gate1_milestone_pct=88.0,
        production_target_pct=95.0,
        min_eval_seeds=5,
        min_validation_tasks=12,
        gpu_train_max_hours=2,
        recommended_gpu_scale="7b",
        training_driver_script="scripts/jepa_x_v2_autonomous_improvement_loop.py",
        cpu_oracle_script="scripts/python_jepa_x2_oracle_verifier.py",
        required_cpu_tools=("python3",),
        local_public_repos=("HiveMind/src/hivemind/security", "xPersonaShield"),
        documented_gaps=(
            "Close cwe611_py_xml_xxe_test and harden Python subprocess/deserialization/SSRF PoCs",
            "Run 5-seed validation-selected evaluation across >= 12 isolated Python tasks",
        ),
    ),
    "rust_verus": CampaignStageSpec(
        stage_index=3,
        domain_key="rust_verus",
        display_name="Stage 3 — Rust & Verus/Z3 Formal Systems (JEPA-RustLM v2 -> X^2)",
        adapter_id="rust_verus_p0",
        hf_repo_id="callensxavier/jepa-rustlm-verus-v1",
        warmstart_ckpt_7b="jepa_rust_verus_v2_7b_p0.pt",
        warmstart_ckpt_15b="jepa_rustlm_15b_p0.pt",
        fallback_ckpt_7b="jepa_rustlm_7b_nf4_p0.pt",
        cpu_ollama_tag="hivemind-jepa-rustlm:v2",
        cpu_gguf_quant="Q4_K_M",
        baseline_score_pct=97.6,
        baseline_audit_note=(
            "Verus+Z3 Pass@8 100.0% (8/8), HumanEval-rs 95.8% (23/24); only -0.40 pt to 98.0% target."
        ),
        gate1_milestone_pct=98.0,
        production_target_pct=99.0,
        min_eval_seeds=5,
        min_validation_tasks=12,
        gpu_train_max_hours=2,
        recommended_gpu_scale="7b",
        training_driver_script="scripts/jepa_x_v2_autonomous_improvement_loop.py",
        cpu_oracle_script="scripts/rust_verus_oracle_verifier.py",
        required_cpu_tools=("python3", "rustc", "cargo"),
        local_public_repos=("rusty-SUNDIALS", "fenris-cmrr"),
        documented_gaps=(
            "Close final +0.40 pt on 5-seed HumanEval-rs / Verus Z3 validation-selected mean",
            "Verify zero regressions on rusty-SUNDIALS and fenris-cmrr cargo release tests",
        ),
    ),
    "bio": CampaignStageSpec(
        stage_index=4,
        domain_key="bio",
        display_name="Stage 4 — Genomics & TDA Biology (JEPA-BioLM v2 -> B2 X^2)",
        adapter_id="biolm_genomics_p0",
        hf_repo_id="callensxavier/jepa-biolm-v1",
        warmstart_ckpt_7b="jepa_bio_v2_7b_p0.pt",
        warmstart_ckpt_15b="jepa_biolm_15b_p0.pt",
        fallback_ckpt_7b="jepa_biolm_7b_nf4_p0.pt",
        cpu_ollama_tag="hivemind-jepa-biolm:v2",
        cpu_gguf_quant="Q4_K_M",
        baseline_score_pct=85.48,
        baseline_audit_note=(
            "Dec 13 audit: 5-seed mean 85.48/100 (best draw 94.84; B1 amendment 78.30 NOT MET "
            "due to 3-task validation overfit); B2 >= 12 validation-task guard implemented."
        ),
        gate1_milestone_pct=89.0,
        production_target_pct=93.0,
        min_eval_seeds=5,
        min_validation_tasks=12,
        gpu_train_max_hours=2,
        recommended_gpu_scale="7b",
        training_driver_script="scripts/train_jepa_x_biolm_b2.py",
        cpu_oracle_script="scripts/biolm_oracle_verifier.py",
        required_cpu_tools=("python3",),
        local_public_repos=(
            "SocrateAI-Scientific-Genetic-pr",
            "SocrateAI-Scientific-Oncology-Epigenetics",
        ),
        documented_gaps=(
            "Run B2 validation-selected 5-seed training with >= 12 held-out bio/TDA tasks",
            "Verify BioPython 1.88 + Inria GUDHI 3.13 + SocrateAI-Scientific-Genetic CPU oracle",
        ),
    ),
    "phys": CampaignStageSpec(
        stage_index=5,
        domain_key="phys",
        display_name="Stage 5 — Symplectic & Stiff ODE Physics (JEPA-PhysLM v2 -> X^2)",
        adapter_id="physlm_sundials_p0",
        hf_repo_id="callensxavier/jepa-physlm-sundials-v1",
        warmstart_ckpt_7b="jepa_phys_v2_7b_p0.pt",
        warmstart_ckpt_15b="jepa_physlm_15b_p0.pt",
        fallback_ckpt_7b="jepa_physlm_7b_nf4_p0.pt",
        cpu_ollama_tag="hivemind-jepa-physlm:v2",
        cpu_gguf_quant="Q4_K_M",
        baseline_score_pct=90.55,
        baseline_audit_note=(
            "Single-draw composite 90.55/100 (Sym R@5 95.3%, Robertson err 2.89e-15); "
            "requires 5-seed verification and Kepler symplectic conservation closure."
        ),
        gate1_milestone_pct=89.0,
        production_target_pct=93.0,
        min_eval_seeds=5,
        min_validation_tasks=12,
        gpu_train_max_hours=2,
        recommended_gpu_scale="7b",
        training_driver_script="scripts/jepa_x_v2_autonomous_improvement_loop.py",
        cpu_oracle_script="scripts/physlm_sundials_oracle_verifier.py",
        required_cpu_tools=("python3",),
        local_public_repos=(
            "rusty-SUNDIALS",
            "SocrateAI-Scientific-DualScaleSimulator",
            "SocrateAI-Scientific-Agora-K3-DarkMatter",
        ),
        documented_gaps=(
            "Replace single-draw 90.55 with verified 5-seed mean >= 89.0%",
            "Close phys_test_kepler_conservation using Stage-0 conservation pre-filter + DOP853/Verlet",
        ),
    ),
    "quantum": CampaignStageSpec(
        stage_index=6,
        domain_key="quantum",
        display_name="Stage 6 — Quantum Circuits, QEC & QuTiP (JEPA-QuantumLM v2 -> X^2)",
        adapter_id="quantum_p0",
        hf_repo_id="callensxavier/jepa-quantumlm-v1",
        warmstart_ckpt_7b="jepa_quantum_v2_7b_p0.pt",
        warmstart_ckpt_15b="jepa_quantumlm_15b_p0.pt",
        fallback_ckpt_7b="jepa_quantumlm_7b_nf4_p0.pt",
        cpu_ollama_tag="hivemind-jepa-quantumlm:v2",
        cpu_gguf_quant="Q4_K_M",
        baseline_score_pct=36.41,
        baseline_audit_note=(
            "Dec 13 audit: 5-seed mean 51.41 included 15 file-presence pts (model-dependent 36.41); "
            "PR #1161 replaced file-presence with real local pytest + rx_decomp deduplication."
        ),
        gate1_milestone_pct=65.0,
        production_target_pct=80.0,
        min_eval_seeds=5,
        min_validation_tasks=12,
        gpu_train_max_hours=3,
        recommended_gpu_scale="7b",
        training_driver_script="scripts/jepa_x_v2_autonomous_improvement_loop.py",
        cpu_oracle_script="scripts/quantumlm_oracle_verifier.py",
        required_cpu_tools=("python3",),
        local_public_repos=(
            "SocrateAI-Scientific-QuantumComputing",
            "triangular-universal-optimality-lean",
            "rusty-SUNDIALS",
        ),
        documented_gaps=(
            "Expand deduplicated Qiskit/Stim/QuTiP pairs (N > 250) with zero train/test overlap",
            "Lift real model-dependent 5-seed score from 36.41 -> >= 65.0 (Gate 1) -> >= 80.0",
        ),
    ),
}


def resolve_ordered_stages(stages: Sequence[str] | None = None) -> tuple[CampaignStageSpec, ...]:
    """Return validated stages preserving canonical order Lean -> Python -> Rust -> Bio -> Physics -> Quantum."""
    if stages is None:
        return tuple(JEPA_X2_STAGE_SPECS[k] for k in CANONICAL_STAGE_ORDER)
    if not stages:
        raise ValueError("stages must not be empty when explicitly specified")
    seen: set[str] = set()
    selected: list[str] = []
    for raw in stages:
        key = str(raw).strip().lower()
        if key not in JEPA_X2_STAGE_SPECS:
            raise KeyError(f"Unknown JEPA-X^2 stage {raw!r}; expected subset of {CANONICAL_STAGE_ORDER}")
        if key not in seen:
            seen.add(key)
            selected.append(key)
    # Enforce canonical execution order so stages never run out of dependency sequence
    ordered = [k for k in CANONICAL_STAGE_ORDER if k in seen]
    return tuple(JEPA_X2_STAGE_SPECS[k] for k in ordered)


@dataclass(frozen=True)
class PipelineFinOpsAudit:
    """FinOps compliance audit against AGENTS.md $150/mo GCP budget & Spot-only governance."""

    gpu_profile: str
    provisioning_model: str
    stages_included: tuple[str, ...]
    total_max_gpu_hours: int
    est_hourly_usd: float
    est_total_campaign_usd: float
    monthly_budget_usd: float
    budget_utilization_pct: float
    uses_on_demand_tpu: bool
    cpu_inference_gpu_vram_mib: int
    compliant: bool
    violations: tuple[str, ...]


def audit_pipeline_finops_budget(
    *,
    gpu_profile: str = "t4",
    stages: Sequence[str] | None = None,
    cycles_per_month: int = 1,
    monthly_budget_usd: float = MONTHLY_GCP_BUDGET_USD,
    allow_on_demand_tpu: bool = False,
) -> PipelineFinOpsAudit:
    """Verify the GPU-training / CPU-inference campaign stays strictly inside AGENTS.md FinOps rules."""
    if gpu_profile not in SPOT_GPU_PROFILES:
        raise KeyError(f"Unknown gpu_profile {gpu_profile!r}; expected one of {sorted(SPOT_GPU_PROFILES)}")
    if isinstance(cycles_per_month, bool) or not isinstance(cycles_per_month, int) or cycles_per_month < 1:
        raise ValueError("cycles_per_month must be an integer >= 1")
    if isinstance(monthly_budget_usd, bool) or not math.isfinite(monthly_budget_usd) or monthly_budget_usd <= 0.0:
        raise ValueError("monthly_budget_usd must be positive and finite")

    specs = resolve_ordered_stages(stages)
    prof = SPOT_GPU_PROFILES[gpu_profile]
    hourly = float(prof["est_hourly_usd"])
    total_hours = sum(s.gpu_train_max_hours for s in specs) * cycles_per_month
    est_total = round(hourly * float(total_hours), 4)
    util_pct = round(100.0 * est_total / float(monthly_budget_usd), 2)

    violations: list[str] = []
    if allow_on_demand_tpu:
        violations.append("On-Demand Cloud TPUs are strictly prohibited by AGENTS.md Section 2.1.")
    if any(s.gpu_train_max_hours > MAX_SPOT_RUN_HOURS for s in specs):
        violations.append(f"Stage exceeds hard Spot wall-clock ceiling ({MAX_SPOT_RUN_HOURS}h).")
    if est_total > monthly_budget_usd:
        violations.append(
            f"Estimated campaign cost ${est_total:.2f} exceeds monthly GCP budget ${monthly_budget_usd:.2f}."
        )

    return PipelineFinOpsAudit(
        gpu_profile=gpu_profile,
        provisioning_model=str(prof["provisioning_model"]),
        stages_included=tuple(s.domain_key for s in specs),
        total_max_gpu_hours=total_hours,
        est_hourly_usd=hourly,
        est_total_campaign_usd=est_total,
        monthly_budget_usd=float(monthly_budget_usd),
        budget_utilization_pct=util_pct,
        uses_on_demand_tpu=bool(allow_on_demand_tpu),
        cpu_inference_gpu_vram_mib=0,
        compliant=len(violations) == 0,
        violations=tuple(violations),
    )


def build_stage_commands(
    spec: CampaignStageSpec,
    *,
    gpu_profile: str = "t4",
    run_tag: str = "x2-cycle1",
) -> dict[str, Any]:
    """Generate exact, copy-ready GPU-training (warm-start) and CPU-inference commands for one stage."""
    if gpu_profile not in SPOT_GPU_PROFILES:
        raise KeyError(f"Unknown gpu_profile {gpu_profile!r}")
    domain_arg = "security" if spec.domain_key == "python" else spec.domain_key
    run_id = f"jepa-x2-s{spec.stage_index}-{spec.domain_key}-{run_tag}"
    if gpu_profile == "local_rtx2070":
        gpu_train_cmd = (
            f"python3 {spec.training_driver_script} "
            f"--domains {domain_arg} --scale 1.5b --init-checkpoint {spec.warmstart_ckpt_15b} "
            f"--max-iters 2 --gpu-budget-seconds {spec.gpu_train_max_hours * 3600}"
        )
    else:
        gpu_train_cmd = (
            f"bash scripts/run_ephemeral_gcp_spot_posttrain.sh "
            f"--gpu {gpu_profile} --domain {domain_arg} --scale {spec.recommended_gpu_scale} "
            f"--max-hours {spec.gpu_train_max_hours} --run-id {run_id}"
        )

    hf_warmstart_cmd = (
        f"hf download {spec.hf_repo_id} {spec.warmstart_ckpt_7b} --local-dir ${{JEPA_CKPT_DIR:-/tmp/jepa_x2_ckpts}}"
    )
    cpu_infer_ollama_cmd = (
        f'CUDA_VISIBLE_DEVICES="" OLLAMA_NUM_GPU=0 ollama run {spec.cpu_ollama_tag} '
        f'--keepalive 0 "Verify {spec.domain_key} task cleanly"'
    )
    cpu_oracle_cmd = f'CUDA_VISIBLE_DEVICES="" uv run --no-sync python {spec.cpu_oracle_script}'
    return {
        "stage_index": spec.stage_index,
        "domain_key": spec.domain_key,
        "warmstart_hf_download": hf_warmstart_cmd,
        "gpu_train_command": gpu_train_cmd,
        "cpu_infer_ollama_command": cpu_infer_ollama_cmd,
        "cpu_oracle_verify_command": cpu_oracle_cmd,
        "gpu_release_policy": (
            "auto_delete_on_exit_and_max_run_duration"
            if gpu_profile != "local_rtx2070"
            else "local_vram_empty_cache_zero_gcp_cost"
        ),
    }


def audit_stage_readiness(
    spec: CampaignStageSpec,
    *,
    repo_root: Path,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit on-disk checkpoint warm-start availability, oracle script presence, and CPU toolchains."""
    eff_ckpt_dir = ckpt_dir if ckpt_dir is not None else DEFAULT_JEPA_CKPT_DIR
    ckpt_7b_present = (eff_ckpt_dir / spec.warmstart_ckpt_7b).is_file()
    ckpt_15b_present = (eff_ckpt_dir / spec.warmstart_ckpt_15b).is_file()
    fallback_present = (eff_ckpt_dir / spec.fallback_ckpt_7b).is_file()
    oracle_present = (repo_root / spec.cpu_oracle_script).is_file()
    driver_present = (repo_root / spec.training_driver_script).is_file()
    tools = {tool: bool(shutil.which(tool)) for tool in spec.required_cpu_tools}

    if ckpt_7b_present:
        warmstart_source = f"local:{eff_ckpt_dir / spec.warmstart_ckpt_7b}"
    elif ckpt_15b_present:
        warmstart_source = f"local:{eff_ckpt_dir / spec.warmstart_ckpt_15b}"
    elif fallback_present:
        warmstart_source = f"local_fallback:{eff_ckpt_dir / spec.fallback_ckpt_7b}"
    else:
        warmstart_source = f"hf_pull:{spec.hf_repo_id}/{spec.warmstart_ckpt_7b}"

    return {
        "stage_index": spec.stage_index,
        "domain_key": spec.domain_key,
        "display_name": spec.display_name,
        "warmstart_source": warmstart_source,
        "local_ckpt_7b_present": ckpt_7b_present,
        "local_ckpt_15b_present": ckpt_15b_present,
        "training_driver_present": driver_present,
        "cpu_oracle_present": oracle_present,
        "cpu_tools_available": tools,
        "cpu_oracle_ready": bool(oracle_present and all(tools.values())),
    }


@dataclass(frozen=True)
class StageRunMetrics:
    """Observed metrics from one completed GPU-training + CPU-inference iteration of a stage."""

    domain_key: str
    max_p0_annihilation: float
    wiki_prose_nll_delta: float
    lambada_prose_nll_delta: float
    rankme: float
    five_seed_mean_pct: float
    eval_seeds_count: int
    validation_tasks_count: int
    zero_train_test_overlap: bool
    cpu_inference_verified: bool
    cpu_inference_vram_mib: int
    zero_private_tokens: bool


@dataclass(frozen=True)
class StagePromotionVerdict:
    """Deterministic 5-gate monotonic promotion ratchet verdict for a completed stage run."""

    domain_key: str
    decision: str  # "PROMOTE_AND_ADVANCE" | "RETRY_WITH_TURN2_HARD_NEGATIVES" | "HOLD_REJECT_REGRESSION"
    milestone_reached: str  # "production_target" | "gate1_milestone" | "below_gate1"
    all_safety_gates_passed: bool
    delta_over_baseline_pct: float
    failed_gates: tuple[str, ...]
    next_stage_domain: str | None


def evaluate_stage_promotion_gate(metrics: StageRunMetrics) -> StagePromotionVerdict:
    """Enforce the non-negotiable 5-gate monotonic promotion ratchet before advancing to the next domain."""
    if metrics.domain_key not in JEPA_X2_STAGE_SPECS:
        raise KeyError(f"Unknown domain_key {metrics.domain_key!r}")
    spec = JEPA_X2_STAGE_SPECS[metrics.domain_key]

    failed: list[str] = []
    if not math.isfinite(metrics.max_p0_annihilation) or metrics.max_p0_annihilation >= 1e-5:
        failed.append("gate1_p0_annihilation_exceeded")
    if metrics.wiki_prose_nll_delta > 0.005 or metrics.lambada_prose_nll_delta > 0.005:
        failed.append("gate2_prose_forgetting_exceeded")
    if not math.isfinite(metrics.rankme) or metrics.rankme < 85.0:
        failed.append("gate3_rankme_below_85")
    if metrics.eval_seeds_count < spec.min_eval_seeds:
        failed.append(f"gate4_eval_seeds_below_{spec.min_eval_seeds}")
    if metrics.validation_tasks_count < spec.min_validation_tasks:
        failed.append(f"gate4_validation_tasks_below_{spec.min_validation_tasks}")
    if not metrics.zero_train_test_overlap:
        failed.append("gate4_train_test_leakage_detected")
    if not metrics.cpu_inference_verified or metrics.cpu_inference_vram_mib != 0:
        failed.append("gate5_cpu_zero_vram_inference_failed")
    if not metrics.zero_private_tokens:
        failed.append("gate5_private_token_hygiene_failed")

    delta = round(metrics.five_seed_mean_pct - spec.baseline_score_pct, 4)
    if metrics.five_seed_mean_pct >= spec.production_target_pct:
        milestone = "production_target"
    elif metrics.five_seed_mean_pct >= spec.gate1_milestone_pct:
        milestone = "gate1_milestone"
    else:
        milestone = "below_gate1"

    idx = CANONICAL_STAGE_ORDER.index(spec.domain_key)
    next_domain = CANONICAL_STAGE_ORDER[idx + 1] if idx + 1 < len(CANONICAL_STAGE_ORDER) else None

    safety_ok = len(failed) == 0
    if not safety_ok or delta < 0.0:
        if delta < 0.0:
            failed.append("monotonic_ratchet_regression_below_baseline")
        return StagePromotionVerdict(
            domain_key=spec.domain_key,
            decision="HOLD_REJECT_REGRESSION",
            milestone_reached=milestone,
            all_safety_gates_passed=safety_ok,
            delta_over_baseline_pct=delta,
            failed_gates=tuple(failed),
            next_stage_domain=None,
        )

    if milestone in ("gate1_milestone", "production_target"):
        return StagePromotionVerdict(
            domain_key=spec.domain_key,
            decision="PROMOTE_AND_ADVANCE",
            milestone_reached=milestone,
            all_safety_gates_passed=True,
            delta_over_baseline_pct=delta,
            failed_gates=(),
            next_stage_domain=next_domain,
        )

    return StagePromotionVerdict(
        domain_key=spec.domain_key,
        decision="RETRY_WITH_TURN2_HARD_NEGATIVES",
        milestone_reached=milestone,
        all_safety_gates_passed=True,
        delta_over_baseline_pct=delta,
        failed_gates=(),
        next_stage_domain=None,
    )


def build_continuous_campaign_plan_receipt(
    *,
    repo_root: Path,
    gpu_profile: str = "t4",
    stages: Sequence[str] | None = None,
    ckpt_dir: Path | None = None,
    python_oracle_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and SHA-256 seal the full 6-stage JEPA-X^2 GPU-train / CPU-infer execution receipt."""
    specs = resolve_ordered_stages(stages)
    finops_t4 = audit_pipeline_finops_budget(gpu_profile="t4", stages=[s.domain_key for s in specs])
    finops_l4 = audit_pipeline_finops_budget(gpu_profile="l4", stages=[s.domain_key for s in specs])
    finops_selected = audit_pipeline_finops_budget(gpu_profile=gpu_profile, stages=[s.domain_key for s in specs])

    stage_rows: list[dict[str, Any]] = []
    for spec in specs:
        stage_rows.append(
            {
                "spec": asdict(spec),
                "readiness": audit_stage_readiness(spec, repo_root=repo_root, ckpt_dir=ckpt_dir),
                "commands": build_stage_commands(spec, gpu_profile=gpu_profile),
            }
        )

    payload: dict[str, Any] = {
        "schema": JEPA_X2_CONTINUOUS_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_stage_order": list(CANONICAL_STAGE_ORDER),
        "compute_split_policy": {
            "training": "ephemeral_spot_gpu_or_free_local_rtx2070_auto_release",
            "inference": "cpu_only_zero_vram_gguf_plus_deterministic_oracles",
            "local_t4_min_free_vram_mib": MIN_LOCAL_T4_FREE_VRAM_MIB,
            "protected_t4_dir": PROTECTED_T4_DIR,
            "monthly_gcp_budget_usd": MONTHLY_GCP_BUDGET_USD,
        },
        "finops_audit_selected": asdict(finops_selected),
        "finops_comparison": {
            "spot_t4_full_cycle_usd": finops_t4.est_total_campaign_usd,
            "spot_l4_full_cycle_usd": finops_l4.est_total_campaign_usd,
            "local_rtx2070_full_cycle_usd": 0.0,
        },
        "stages": stage_rows,
        "stage2_python_cpu_oracle_self_check": dict(python_oracle_summary) if python_oracle_summary else None,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload
