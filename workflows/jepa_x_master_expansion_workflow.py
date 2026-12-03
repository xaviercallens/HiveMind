# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Antigravity Dynamic Multi-Agent Master Workflow (`run_workflow`):
JEPA-LeanLM v4 Hardening & Step-by-Step JEPA-X Expansion (Phases 0 -> 6).

Executes sequentially (step by step via `pipeline`) with parallel specialist tracks
(`parallel`) inside each domain phase:
  Preflight — T4 VRAM, GCP Budget & Local Public Project Inventory
  Phase 0   — JEPA-LeanLM v3 -> v4 Hardening (I1-I8, Mathlib4, MiniF2F/ProofNet, DualScale/K3)
  Phase 1   — JEPA-SecLM (CVE Token-DPO 98% + Fuzzer/ASan/Semgrep/PRSecurityScanner + xPersonaShield)
  Phase 2   — JEPA-RustLM / Verus (rustc/Verus/Z3/cargo test + rusty-SUNDIALS + Fenris-CMRR)
  Phase 3   — JEPA-BioLM (ProteinGym/ClinVar/Genomic_Benchmarks + ESMFold/GUDHI + SocrateAI-Scientific-Genetic)
  Phase 4   — JEPA-PhysLM (rusty-SUNDIALS CVODE/IDA/ARKODE + SymPy Conservation + DualScale/K3/TheWell)
  Phase 5   — JEPA-QuantumLM (Qiskit/PennyLane/Stim + Cohn-Kumar Triangular Optimality + Yukawa/GPE)
  Phase 6   — Federated HiveMind Swarm Linear Fusion in ker(V_0) (Theorem T23) & Zero-VRAM Router Audit

Args (validated against jepa_x_master_expansion_workflow.json):
  - mode: "blueprint_and_audit" (default, CPU-safe) | "execute_step_by_step" (full T4 training)
  - phases: ordered list of phase IDs to execute (defaults to all 6 phases 0..5)
  - scales: ["1.5b", "7b"]
  - run_phase6_fusion: bool (default True)
  - min_free_vram_mib: int (default 4300)
"""

import json
from pathlib import Path

WORKTREE = "/mnt/disks/disk-socrateai-local-1/hivemind_work/wt-jepa-run7"
SPEC_PATH = Path(f"{WORKTREE}/artifacts/experiments/JEPA_X_MASTER_PROGRAM_SPEC.json")

_spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
_cfg = args if isinstance(globals().get("args"), dict) else {}

MODE = _cfg.get("mode", "blueprint_and_audit")
ALL_PHASE_MAP = {p["id"]: p for p in _spec["phases"]}
REQUESTED_PHASES = _cfg.get("phases", [p["id"] for p in _spec["phases"]])
SCALES = _cfg.get("scales", ["1.5b", "7b"])
RUN_PHASE6 = _cfg.get("run_phase6_fusion", True)
MIN_FREE_VRAM_MIB = int(_cfg.get("min_free_vram_mib", 4300))

selected_phases = [ALL_PHASE_MAP[pid] for pid in REQUESTED_PHASES if pid in ALL_PHASE_MAP]
if not selected_phases:
    raise ValueError(f"No valid phases selected from {REQUESTED_PHASES}")

log(
    f"JEPA-X Master Workflow starting | mode={MODE} | scales={SCALES} | "
    f"phases={[p['id'] for p in selected_phases]} | vram_floor={MIN_FREE_VRAM_MIB} MiB"
)

# ---------------------------------------------------------------------------
# Stage 0: Global Preflight, Hardware/Cost Guardrails & Local Repo Inventory
# ---------------------------------------------------------------------------
phase("Preflight: T4 VRAM, Cost Governance & Local Project Inventory")
preflight = await agent(
    (
        "Perform a read-only preflight check for the JEPA-X Master Expansion Program:\n"
        f"1. Read {SPEC_PATH} and verify every local public project path listed across "
        f"{[p['id'] for p in selected_phases]} exists on disk.\n"
        f"2. Run `nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader` "
        f"and verify free VRAM vs the hard floor of {MIN_FREE_VRAM_MIB} MiB (never touch /opt/hivemind/t4/ or peer processes).\n"
        "3. Check live JEPA-LeanLM CPU embedder (:8096, must be 0 MiB VRAM) and endpoint (:8094) health.\n"
        "4. Verify toolchains available locally: lean, cargo/rustc, python3, pytest, hf/datasets, qiskit/pennylane/sympy/esmfold if installed.\n"
        "5. Confirm zero private-repo tokens appear in the master spec or workflow scripts."
    ),
    schema={
        "type": "object",
        "properties": {
            "free_vram_mib": {"type": "number"},
            "embedder_8096_zero_vram": {"type": "boolean"},
            "present_local_projects": {"type": "array", "items": {"type": "string"}},
            "missing_local_projects": {"type": "array", "items": {"type": "string"}},
            "available_toolchains": {"type": "array", "items": {"type": "string"}},
            "missing_toolchains": {"type": "array", "items": {"type": "string"}},
            "security_hygiene_ok": {"type": "boolean"},
            "ready_to_proceed": {"type": "boolean"},
        },
        "required": [
            "free_vram_mib",
            "embedder_8096_zero_vram",
            "present_local_projects",
            "missing_local_projects",
            "available_toolchains",
            "missing_toolchains",
            "security_hygiene_ok",
            "ready_to_proceed",
        ],
    },
    role="JEPA-X Preflight Auditor",
)
log(
    f"Preflight: free_vram={preflight['free_vram_mib']} MiB | "
    f"local_projects={len(preflight['present_local_projects'])} present / "
    f"{len(preflight['missing_local_projects'])} missing | "
    f"toolchains={preflight['available_toolchains']} | hygiene={preflight['security_hygiene_ok']}"
)
if not preflight["security_hygiene_ok"]:
    raise RuntimeError("Preflight security hygiene gate failed; halting before domain phases.")


# ---------------------------------------------------------------------------
# Per-Domain Phase Runner (executed strictly step-by-step via `pipeline`)
# ---------------------------------------------------------------------------
async def run_domain_phase(p: dict) -> dict:
    pid = p["id"]
    pname = p["name"]
    phase(f"{pname} [{pid}]")
    log(f"Starting {pname} | adapter={p['adapter_tag']} | mode={MODE}")

    local_projects_json = json.dumps(p["local_projects"], indent=2)
    datasets_json = json.dumps(p["public_datasets"], indent=2)
    oracle_json = json.dumps(p["deterministic_oracle"], indent=2)
    views_json = json.dumps(p["jepa_views"], indent=2)
    targets_json = json.dumps(p["target_metrics"], indent=2)

    # Track 1 & Track 2 run in parallel: Dataset/Local-Benchmark Harvest + Oracle Harness Engineering
    prep_tracks = [
        (
            f"{p['adapter_tag']} Dataset & Local-Repo Harvester",
            (
                f"Domain Phase: {pname} ({pid}), mode={MODE}.\n"
                f"Objective: {p['objective']}\n"
                f"JEPA Views & Symmetry:\n{views_json}\n"
                f"User's Local Public Projects to leverage:\n{local_projects_json}\n"
                f"Hugging Face & Public Datasets to integrate:\n{datasets_json}\n"
                "Tasks:\n"
                "1. Inspect the local public project directories above and extract concrete benchmark files, "
                "theorems, Rust crates, solvers, or test suites usable as View A <-> View B evaluation pairs.\n"
                "2. Specify exact Hugging Face `datasets` / GitHub loading recipes, train/valid/test deduplication "
                "splits, and symmetry augmentation functions (e.g., alpha-renaming, synonymous codons, unit rescaling, "
                "qubit permutation) preserving zero train/test leakage.\n"
                "3. Strictly exclude any private-repo or forbidden tokens; use public scientific repos only.\n"
                "Return a concise, concrete benchmark manifest plan and readiness score."
            ),
        ),
        (
            f"{p['adapter_tag']} Deterministic Oracle Engineer",
            (
                f"Domain Phase: {pname} ({pid}), mode={MODE}.\n"
                f"Deterministic Oracle Spec:\n{oracle_json}\n"
                f"Target Metrics:\n{targets_json}\n"
                f"Available Toolchains from Preflight: {preflight['available_toolchains']}\n"
                f"Missing Toolchains from Preflight: {preflight['missing_toolchains']}\n"
                "Tasks:\n"
                "1. Audit or design the sandboxed deterministic oracle verifier script for this domain, "
                "returning structured JSON `{passed: bool, dense_reward: float in [0,1], error_trace: str, elapsed_s: float}`.\n"
                "2. Verify how the dense partial-credit reward (Improvement I1) and error-trace self-repair hook "
                "(Improvement I6) + oracle-rejected hard-negative mining hook (Improvement I7) connect to the verifier.\n"
                "3. List any exact pip/cargo/system dependencies needed if missing locally, staying inside $150/mo GCP "
                "and 0-VRAM CPU-verifier constraints.\n"
                "Return oracle readiness, exact verification command, and blockers if any."
            ),
        ),
    ]

    prep_results = await parallel(
        prep_tracks,
        lambda item: agent(
            item[1],
            schema={
                "type": "object",
                "properties": {
                    "ready": {"type": "boolean"},
                    "local_assets_verified": {"type": "array", "items": {"type": "string"}},
                    "hf_datasets_planned": {"type": "array", "items": {"type": "string"}},
                    "concrete_actions": {"type": "array", "items": {"type": "string"}},
                    "blockers": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "ready",
                    "local_assets_verified",
                    "hf_datasets_planned",
                    "concrete_actions",
                    "blockers",
                ],
            },
            role=item[0],
        ),
    )
    dataset_report, oracle_report = prep_results[0], prep_results[1]
    log(
        f"[{pid}] Prep done | dataset_ready={dataset_report['ready']} "
        f"({len(dataset_report['local_assets_verified'])} local assets) | "
        f"oracle_ready={oracle_report['ready']} (blockers={len(oracle_report['blockers'])})"
    )

    # Track 3: Training / Evaluation Plan or Execution inside ker(V_0)
    if MODE == "execute_step_by_step":
        exec_prompt = (
            f"EXECUTE Domain Phase {pname} ({pid}) on scales={SCALES} strictly inside orthogonal null-space ker(V_0):\n"
            f"1. Enforce T4 VRAM guard: `nvidia-smi` free VRAM >= {MIN_FREE_VRAM_MIB} MiB (evict idle Ollama if needed; "
            "never kill peer processes or modify /opt/hivemind/t4/).\n"
            f"2. Train/evaluate specialist adapter `{p['adapter_tag']}` using mid_top12 P_0 (layers 16..27), "
            "GradCache B=16 mean-centered + spherical InfoNCE + unit-sphere VICReg (0.35) + symmetry contrastive loss "
            "+ P_0-Oracle-GRPO (I1 stratified replay <=2/item, KL anchor to Base, dense partial-credit oracle shaping, "
            "Kernel-Contrastive JEPA margin T12/T16).\n"
            f"3. Evaluate Base vs Unproj control vs `{p['adapter_tag']}` on the real deterministic oracle (Pass@8, "
            "Self-JEPA@1, Random@1) AND Dual-Prose zero-forgetting (WikiText-2 test + disjoint LAMBADA) AND max ||BAV_0^T||.\n"
            f"4. Seal atomic JSON receipt under {WORKTREE}/artifacts/experiments/ with sha256 and 0 private tokens.\n"
            f"Context from Dataset Harvester: {dataset_report}\n"
            f"Context from Oracle Engineer: {oracle_report}"
        )
    else:
        exec_prompt = (
            f"AUDIT & BLUEPRINT (CPU-only, do NOT launch GPU training) for Domain Phase {pname} ({pid}) on scales={SCALES}:\n"
            f"1. Check existing receipts in {WORKTREE}/artifacts/experiments/ and /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/ "
            f"for baseline reference: {p['baseline_reference']}.\n"
            f"2. Produce the exact reproducible CLI command, VRAM budget estimate (<= 11,000 MiB leaving >= {MIN_FREE_VRAM_MIB} MiB free), "
            "estimated T4 wall-clock hours, and exact 5-gate promotion criteria for adapter "
            f"`{p['adapter_tag']}` (mid_top12 P_0 + I1-I8 stack).\n"
            f"Context from Dataset Harvester: {dataset_report}\n"
            f"Context from Oracle Engineer: {oracle_report}"
        )

    train_eval_report = await agent(
        exec_prompt,
        schema={
            "type": "object",
            "properties": {
                "executed_gpu": {"type": "boolean"},
                "receipt_path": {"type": "string"},
                "key_metrics_summary": {"type": "string"},
                "estimated_t4_hours": {"type": "number"},
                "recommended_cli": {"type": "string"},
                "blockers": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "executed_gpu",
                "receipt_path",
                "key_metrics_summary",
                "estimated_t4_hours",
                "recommended_cli",
                "blockers",
            ],
        },
        role=f"{p['adapter_tag']} P0 Trainer & Evaluator",
    )

    # Track 4: 5-Gate Domain Promotion Ratchet
    gate_verdict = await agent(
        (
            f"Evaluate the 5 universal JEPA-X promotion gates for {pname} ({pid}, mode={MODE}):\n"
            f"Universal Gates: {json.dumps(_spec['universal_promotion_gates'], indent=2)}\n"
            f"Domain Target Metrics: {targets_json}\n"
            f"Dataset Report: {dataset_report}\n"
            f"Oracle Report: {oracle_report}\n"
            f"Train/Eval Report: {train_eval_report}\n"
            "Return verdict in {PROMOTE_TO_SWARM, READY_FOR_GPU_EXECUTION, HOLD_FIX_BLOCKERS} and prioritized actions."
        ),
        schema={
            "type": "object",
            "properties": {
                "phase_id": {"type": "string"},
                "adapter_tag": {"type": "string"},
                "verdict": {
                    "type": "string",
                    "enum": ["PROMOTE_TO_SWARM", "READY_FOR_GPU_EXECUTION", "HOLD_FIX_BLOCKERS"],
                },
                "passed_gates": {"type": "array", "items": {"type": "string"}},
                "open_gates": {"type": "array", "items": {"type": "string"}},
                "next_steps": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "phase_id",
                "adapter_tag",
                "verdict",
                "passed_gates",
                "open_gates",
                "next_steps",
            ],
        },
        role=f"{p['adapter_tag']} 5-Gate Ratchet",
    )
    log(
        f"[{pid}] GATE VERDICT={gate_verdict['verdict']} | "
        f"passed={len(gate_verdict['passed_gates'])} open={len(gate_verdict['open_gates'])} | "
        f"est_t4_h={train_eval_report['estimated_t4_hours']}"
    )

    if MODE == "execute_step_by_step" and gate_verdict["verdict"] == "HOLD_FIX_BLOCKERS":
        raise RuntimeError(
            f"Step-by-step promotion ratchet halted at {pid}: open_gates={gate_verdict['open_gates']}"
        )

    # Track 5: Hugging Face Model + Dataset + Explanatory Paper + Real Local/GitHub Project Tests Release
    hf_release_report = None
    if MODE == "execute_step_by_step" and gate_verdict["verdict"] == "PROMOTE_TO_SWARM":
        hf_release_report = await agent(
            (
                f"Publish the promoted {pname} ({pid}, adapter `{p['adapter_tag']}`) release bundle to Hugging Face & GitHub:\n"
                f"1. Use {WORKTREE}/scripts/publish_jepa_x_model_bundle_hf.py (`stage_release_bundle` + `push_bundle_to_huggingface`).\n"
                "2. Include: (a) projected P_0 adapter checkpoint / GGUF canary + HF Model Card; "
                "(b) curated public View A <-> View B & symmetry benchmark dataset + HF Dataset Card; "
                "(c) explanatory LaTeX + compiled PDF paper (`paper.tex` + `paper.pdf`, 0 errors) committed to both HF & GitHub; "
                f"(d) real end-to-end test execution receipts against the user's local/GitHub projects ({local_projects_json}).\n"
                "3. Verify 0 private tokens across the entire staged bundle; if HF_TOKEN is not yet logged in, "
                "leave status=STAGED_AWAITING_HF_TOKEN so the hourly orchestrator auto-pushes once logged in.\n"
                f"Context — Train/Eval Report: {train_eval_report}\nGate Verdict: {gate_verdict}"
            ),
            schema={
                "type": "object",
                "properties": {
                    "bundle_dir": {"type": "string"},
                    "hf_upload_status": {"type": "string"},
                    "paper_pdf_ready": {"type": "boolean"},
                    "real_project_tests_passed": {"type": "boolean"},
                    "github_committed": {"type": "boolean"},
                },
                "required": [
                    "bundle_dir",
                    "hf_upload_status",
                    "paper_pdf_ready",
                    "real_project_tests_passed",
                    "github_committed",
                ],
            },
            role=f"{p['adapter_tag']} HF/GitHub Publisher",
        )
        log(
            f"[{pid}] HF/GitHub Release: status={hf_release_report['hf_upload_status']} "
            f"pdf={hf_release_report['paper_pdf_ready']} real_tests={hf_release_report['real_project_tests_passed']}"
        )

    return {
        "phase_id": pid,
        "name": pname,
        "adapter_tag": p["adapter_tag"],
        "dataset": dataset_report,
        "oracle": oracle_report,
        "train_eval": train_eval_report,
        "gate": gate_verdict,
        "hf_release": hf_release_report,
    }


phase_results = await pipeline(selected_phases, run_domain_phase)

# ---------------------------------------------------------------------------
# Stage 6: Federated HiveMind Swarm Linear Fusion (T23) & Master Synthesis
# ---------------------------------------------------------------------------
fusion_report = None
if RUN_PHASE6:
    phase("Phase 6: Federated HiveMind Swarm ker(V_0) Linear Fusion & Zero-VRAM Router (T23)")
    fusion_spec_json = json.dumps(_spec["phase6_federated_swarm_integration"], indent=2)
    fusion_report = await agent(
        (
            f"Synthesize Phase 6 Federated HiveMind Swarm integration (mode={MODE}):\n"
            f"Fusion Spec:\n{fusion_spec_json}\n"
            f"Completed Phase Reports:\n{json.dumps([r['gate'] for r in phase_results], indent=2)}\n"
            "Tasks:\n"
            f"1. Verify compatibility with {WORKTREE}/scripts/verify_federated_p0_swarm_fusion.py (Theorem T23, "
            "99.99% spectral energy baseline) and the zero-VRAM CPU embedder (:8096) centroid router.\n"
            "2. Confirm the 1.54B Q8_0 -> 7.62B Q4_K_M JEPA-energy escalation cascade (I8) fits inside the "
            "$150/mo GCP budget + free RTX 2070 / T4 Spot / BOINC volunteer GPU swarm.\n"
            "3. Produce an ordered master execution schedule with exact cumulative T4 GPU hours, milestones, "
            "and publication/PR/Zenodo checkpoints."
        ),
        schema={
            "type": "object",
            "properties": {
                "overall_verdict": {
                    "type": "string",
                    "enum": ["READY_FOR_STEP_BY_STEP_EXECUTION", "SWARM_PROMOTED", "HOLD_RESOLVE_BLOCKERS"],
                },
                "total_estimated_t4_hours": {"type": "number"},
                "ordered_milestones": {"type": "array", "items": {"type": "string"}},
                "critical_dependencies": {"type": "array", "items": {"type": "string"}},
                "executive_summary": {"type": "string"},
            },
            "required": [
                "overall_verdict",
                "total_estimated_t4_hours",
                "ordered_milestones",
                "critical_dependencies",
                "executive_summary",
            ],
        },
        role="JEPA-X Master Swarm Architect",
    )
    log(
        f"PHASE 6 VERDICT: {fusion_report['overall_verdict']} | "
        f"est_total_t4_h={fusion_report['total_estimated_t4_hours']}"
    )
    for m in fusion_report["ordered_milestones"]:
        log(f"  - {m}")

{
    "mode": MODE,
    "scales": SCALES,
    "preflight": preflight,
    "phases": [r["gate"] for r in phase_results],
    "phase6_fusion": fusion_report,
}
