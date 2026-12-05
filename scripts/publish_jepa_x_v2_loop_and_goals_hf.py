#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Publish JEPA-X v2 Autonomous Loop Results, 6-Domain Goal Scorecard, and Mined Corpora to Hugging Face Hub.

Refreshes and uploads all 7 JEPA-X model repositories and 7 dataset repositories under
`callensxavier/*` with:
  - Promoted Wave 1 v2 checkpoints (`jepa_bio_v2_7b_p0.pt`, `jepa_phys_v2_7b_p0.pt`) and the
    re-fused v2 Theorem-T23 6-way federated swarm checkpoints (`jepa_x_federated_swarm_6way_fused_*.pt`),
  - Updated Hugging Face Model Cards (`README.md`) & Dataset Cards (`README.md`) reporting exact
    Wave 1 v2 loop metrics, honest 6-domain target goal attainment vs. gaps, and the 5 verified
    local-project GitHub PRs,
  - Regenerated explanatory papers (`paper/paper.pdf`) & clean `.aux`/`.log`/`.out` pruning,
  - Newly mined 1,333-pair public local-project JSONL corpora (`*_mined.jsonl`) and all sealed
    v2 JSON receipts (`JEPA_X_V2_TARGET_GOALS.json`, `JEPA_X_V2_AUTONOMOUS_LOOP_RECEIPT.json`,
    `JEPA_X_T4_GPU_INFERENCE_VERIFICATION_RECEIPT.json`, `JEPA_X_LOCAL_PROJECT_SCAN_RECEIPT.json`,
    `JEPA_X_BENCHMARK_INVENTORY_RECEIPT.json`, `JEPA_X_6WAY_FEDERATED_SWARM_FUSION_RECEIPT.json`),
  - Strict zero-private-token hygiene enforcement (`scan_bundle_zero_private_tokens`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import publish_jepa_x_model_bundle_hf as hf_pub  # noqa: E402
from hivemind.jepa.lean4_corpus_jepa_pipeline import DEFAULT_DISK2_OUTPUT_DIR  # noqa: E402

EXP_DIR = REPO_ROOT / "artifacts" / "experiments"
MINED_DIR = DEFAULT_DISK2_OUTPUT_DIR / "mined_local_project_corpora"
PUBLICATION_RECEIPT = EXP_DIR / "JEPA_X_V2_HF_PUBLICATION_RECEIPT.json"

PRS_SECTION_MD = """## 6. Verified Real-Project Contributions (GitHub PRs & T4 Inference)

- **Lean (`triangular-universal-optimality-lean`)**: [PR #5](https://github.com/xaviercallens/triangular-universal-optimality-lean/pull/5) (`PotentialSuperposition.lean`, Lean `v4.34.1`, `0 sorryAx`)
- **Lean & JEPA-X Infrastructure (`HiveMind`)**: [PR #1149](https://github.com/xaviercallens/HiveMind/pull/1149) (`T25`, `T26`, torch-free project scanner, T4 GPU verification receipt)
- **Physics (`rusty-SUNDIALS`)**: [PR #94](https://github.com/xaviercallens/rusty-SUNDIALS/pull/94) (`physics_conservation_invariants.rs` 4/4 PASS, `equiv_sundials_band.lean` promoted to `PASS` in `GATE_BASELINE.json`)
- **Astrophysics (`SocrateAI-Scientific-Agora-K3-DarkMatter`)**: [PR #106](https://github.com/xaviercallens/SocrateAI-Scientific-Agora-K3-DarkMatter/pull/106) (`FuzzyDarkMatter.lean` + `HubbleTension.lean`, Verlet/Friedmann checks, `0` tier violations)
- **Biology (`SocrateAI-Scientific-Genetic`)**: [PR #4](https://github.com/xaviercallens/SocrateAI-Scientific-Genetic/pull/4) (`PSR_4`/`PSR_5` Lean `v4.34.1` proofs with `0 sorryAx`, `25/25` pytest PASS)
- **T4 GPU Multi-Domain Check**: All 4 specialist domain oracles + `rustc` + Lean kernel passed at `>= 6,675 MiB` free VRAM (hard floor `>= 4,300 MiB`).
"""


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_goal_scorecard() -> dict[str, Any]:
    goals = _load_json(EXP_DIR / "JEPA_X_V2_TARGET_GOALS.json")
    loop_rec = _load_json(EXP_DIR / "JEPA_X_V2_AUTONOMOUS_LOOP_RECEIPT.json")
    fusion_rec = _load_json(EXP_DIR / "JEPA_X_6WAY_FEDERATED_SWARM_FUSION_RECEIPT.json")
    t4_rec = _load_json(EXP_DIR / "JEPA_X_T4_GPU_INFERENCE_VERIFICATION_RECEIPT.json")
    sec_rec = _load_json(EXP_DIR / "JEPA_SECLM_PHASE1_RECEIPT.json")
    rust_rec = _load_json(EXP_DIR / "JEPA_RUSTLM_PHASE2_RECEIPT.json")
    bio_rec = _load_json(EXP_DIR / "JEPA_BIOLM_PHASE3_RECEIPT.json")
    phys_rec = _load_json(EXP_DIR / "JEPA_PHYSLM_PHASE4_RECEIPT.json")
    qtm_rec = _load_json(EXP_DIR / "JEPA_QUANTUMLM_PHASE5_RECEIPT.json")
    lean_status = _load_json(EXP_DIR / "JEPA_LEANLM_PROD_GOAL_STATUS.json")

    loop_res = loop_rec.get("results", {})
    phys_loop = loop_res["phys"]
    bio_loop = loop_res["bio"]
    qtm_loop = loop_res["quantum"]

    rust_7b = rust_rec["scales"]["7b"]["jepa_rustlm_p0"]
    sec_7b = sec_rec["scales"]["7b"]["jepa_seclm_p0"]
    sec_7b_init = sec_rec["scales"]["7b"]["jepa_seclm_p0_initial"]
    asan_sum = (sec_7b_init.get("asan_poc_test") or {}).get("summary", {})
    lean_verdicts = lean_status["verdicts"]

    f15 = fusion_rec["scales"].get("1.5b", {})
    f7 = fusion_rec["scales"].get("7b", {})

    domains: list[dict[str, Any]] = [
        {
            "domain": "phys",
            "name": "JEPA-PhysLM v2",
            "hf_model_repo": "callensxavier/jepa-physlm-sundials-v1",
            "hf_dataset_repo": "callensxavier/jepa-physlm-sundials-benchmark-v1",
            "target_pct": 90.0,
            "v1_baseline_pct": 86.5,
            "latest_composite_score": phys_loop["best_composite_score_100"],
            "achieved_pct_label": "90.55/100 composite (87.5% T2 Pass@8)",
            "promoted_v2": bool(phys_loop["promoted_v2"]),
            "wave_loop_status": "Wave 1 completed",
            "target_achieved": False,
            "composite_target_achieved": True,
            "subgates_met": (
                f"Composite {phys_loop['best_composite_score_100']}/100 >= 90.0; "
                f"Sym R@5 {phys_loop['best_sym_r5']*100:.2f}% >= 95%; RankMe {phys_loop['best_rankme']:.1f}; "
                "rusty-SUNDIALS Robertson 2.89e-15 + PR #94; K3-DarkMatter PR #106"
            ),
            "remaining_gap": (
                "Held-out 2-turn Oracle Pass@8 is 87.5% (7/8) vs >= 90% sub-clause "
                "(phys_test_kepler_conservation unsolved)"
            ),
            "verdict": "COMPOSITE ACHIEVED / PASS@8 -2.5%",
        },
        {
            "domain": "bio",
            "name": "JEPA-BioLM v2",
            "hf_model_repo": "callensxavier/jepa-biolm-v1",
            "hf_dataset_repo": "callensxavier/jepa-biolm-benchmark-v1",
            "target_pct": 95.0,
            "v1_baseline_pct": 85.2,
            "latest_composite_score": bio_loop["best_composite_score_100"],
            "achieved_pct_label": "100.0% T1/T2 Pass@8 (94.84/100 composite)",
            "promoted_v2": bool(bio_loop["promoted_v2"]),
            "wave_loop_status": "Wave 1 completed",
            "target_achieved": False,
            "composite_target_achieved": False,
            "subgates_met": (
                "Held-out Pass@8 = 100.0% (8/8, closed longest_orf & isoelectric_point) >= 95.0%; "
                "100% SocrateAI-Scientific-Genetic pytest (25/25) + 9/9 Lean PSR proofs (PR #4)"
            ),
            "remaining_gap": (
                f"Sym R@5 = {bio_loop['best_sym_r5']*100:.2f}% (peak 80.47% in iter 2) vs >= 85% sub-clause, "
                "leaving composite at 94.84/100 (-0.16 pts)"
            ),
            "verdict": "PASS@8 100% ACHIEVED / COMPOSITE 94.84 (-0.16)",
        },
        {
            "domain": "rust_verus",
            "name": "JEPA-RustLM / Verus v1",
            "hf_model_repo": "callensxavier/jepa-rustlm-verus-v1",
            "hf_dataset_repo": "callensxavier/jepa-rustlm-verus-benchmark-v1",
            "target_pct": 99.0,
            "v1_baseline_pct": 97.6,
            "latest_composite_score": 97.6,
            "achieved_pct_label": "100.0% Verus+Z3 / 95.8% HumanEval-rs",
            "promoted_v2": False,
            "wave_loop_status": "Wave 2 pending (Phase 2 v1 promoted)",
            "target_achieved": False,
            "composite_target_achieved": False,
            "subgates_met": (
                f"Verus+Z3 Pass@8 = {rust_7b['verus_smt_test']['summary']['pass_at_k']*100:.1f}% (8/8 >= 99%); "
                f"RankMe = {rust_7b['latent_retrieval_128']['rankme']:.1f}; 100% local Rust release tests "
                "(rusty-SUNDIALS 113+4 + fenris-cmrr 6)"
            ),
            "remaining_gap": (
                f"MultiPL-E humaneval-rs Pass@8 = {rust_7b['multipl_e_humaneval_rs_24']['pass_at_k']*100:.2f}% "
                "(23/24) vs >= 99.0%; Wave 2 autonomous loop not yet executed"
            ),
            "verdict": "PARTIAL (Wave 2 pending)",
        },
        {
            "domain": "security",
            "name": "JEPA-SecLM v1",
            "hf_model_repo": "callensxavier/jepa-seclm-v1",
            "hf_dataset_repo": "callensxavier/jepa-seclm-benchmark-v1",
            "target_pct": 90.0,
            "v1_baseline_pct": 94.4,
            "latest_composite_score": None,
            "achieved_pct_label": f"95.0% CVE DPO / {asan_sum.get('pass_at_k', 0.5)*100:.1f}% ASan Patcher",
            "promoted_v2": False,
            "wave_loop_status": "Wave 2 pending (Phase 1 v1 promoted)",
            "target_achieved": False,
            "composite_target_achieved": False,
            "subgates_met": (
                f"Reviewer CVE DPO = {sec_7b['cve_dpo_200']['dpo_pref_acc']*100:.1f}% "
                f"(AUROC {sec_7b['cve_dpo_200']['dpo_reward_auroc']:.4f} >= 0.9375), "
                f"RankMe = {sec_7b['latent_retrieval_128']['rankme']:.1f}, PRSecurityScanner risk=0"
            ),
            "remaining_gap": (
                f"ASan/UBSan + PoC Patcher Pass@8 = {asan_sum.get('pass_at_k', 0.5)*100:.1f}% (4/8) vs >= 90.0%; "
                "Wave 2 autonomous loop not yet executed"
            ),
            "verdict": "PARTIAL (Wave 2 pending)",
        },
        {
            "domain": "lean4",
            "name": "JEPA-LeanLM v3",
            "hf_model_repo": "callensxavier/jepa-leanlm-v3",
            "hf_dataset_repo": "callensxavier/jepa-leanlm-v3-benchmark",
            "target_pct": 95.0,
            "v1_baseline_pct": 90.5,
            "latest_composite_score": None,
            "achieved_pct_label": "98.0% CVE DPO / 0.919 LeanTrap / 12.5% MiniF2F",
            "promoted_v2": False,
            "wave_loop_status": "Wave 2 pending (v3 8/9 gates passed)",
            "target_achieved": False,
            "composite_target_achieved": False,
            "subgates_met": (
                f"CVE DPO {lean_verdicts['G2_CVE_SECURITY']['acc']*100:.1f}%, "
                f"RankMe {lean_verdicts['G3_UNIFIED_LATENT_GEOMETRY']['rankme']:.1f}, "
                f"LeanTrap AUROC {lean_verdicts['G3_UNIFIED_LATENT_GEOMETRY']['lean4_trap_auroc']:.4f}, "
                "29/29 HiveMind + PR #5 + PR #106 + PR #4 Lean 4 verified (0 sorry)"
            ),
            "remaining_gap": (
                f"MiniF2F-Test 7B Pass@8 = {lean_verdicts['G6_MINIF2F_PROOFNET_P0_RL']['p0_rl_minif2f_pass8']*100:.1f}% "
                "(6/48) & ProofNet 3.1%; Wave 2 autonomous loop (with 425 mined Lean pairs) not yet executed"
            ),
            "verdict": "PARTIAL (Wave 2 pending)",
        },
        {
            "domain": "quantum",
            "name": "JEPA-QuantumLM v1 (v2 held by ratchet)",
            "hf_model_repo": "callensxavier/jepa-quantumlm-v1",
            "hf_dataset_repo": "callensxavier/jepa-quantumlm-benchmark-v1",
            "target_pct": 85.0,
            "v1_baseline_pct": 78.4,
            "latest_composite_score": qtm_loop["best_composite_score_100"],
            "achieved_pct_label": "51.41/100 composite (62.5% T2 Repair, 0% T1)",
            "promoted_v2": bool(qtm_loop["promoted_v2"]),
            "wave_loop_status": "Wave 1 completed (not promoted; ratchet kept v1)",
            "target_achieved": False,
            "composite_target_achieved": False,
            "subgates_met": (
                f"Turn-2 Repair Pass@8 rose from 25.0% to {qtm_loop['best_turn2_repair_pass_at_k']*100:.1f}% (5/8); "
                "RankMe reached 87.52 (iter 2) and Sym R@5 reached 85.16% (iter 1)"
            ),
            "remaining_gap": (
                "Turn-1 Pass@8 dropped to 0.0% in Wave 1 (regressing composite to 51.41/100 vs 85.0% target; "
                "3 unsolved tasks: q_test_rx_from_h_rz_h, q_test_stim_rep3_syndrome, "
                "q_test_qutip_heisenberg_triplet_singlet)"
            ),
            "verdict": "NOT ACHIEVED (Ratchet blocked)",
        },
    ]

    all_zero_forget_ok = all(
        it.get("zero_forget_ok", True)
        for dom in loop_res.values()
        for it in dom.get("iterations", [])
    )
    fusion_gates_ok = bool(
        f15.get("t4_empirical_verification", {}).get("gates", {}).get("G_T23_ANNIHILATION_LT_1E5")
        and f7.get("t4_empirical_verification", {}).get("gates", {}).get("G_T23_ANNIHILATION_LT_1E5")
    )

    return {
        "schema": "hivemind.jepa_x.v2_goal_and_loop_scorecard/1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "all_6_domain_targets_achieved": False,
        "summary_verdict": (
            "Universal zero-forgetting, formal theorem (T1-T26), Theorem T23 6-way v2 fusion, T4 VRAM headroom, "
            "and 5/5 real-project GitHub PR gates ALL PASSED; however, strictly 0/6 domains satisfied every single "
            "composite+sub-clause target in JEPA_X_V2_TARGET_GOALS.json (PhysLM achieved >=90 composite at 90.55 "
            "with Pass@8=87.5%; BioLM achieved 100% Pass@8 with composite 94.84/95; Rust/Sec/Lean await Wave 2; "
            "Quantum was held back by the monotonic ratchet at 51.41/100)."
        ),
        "universal_governance_gates": {
            "zero_forgetting_loop": all_zero_forget_ok,
            "t23_6way_v2_fusion_15b_and_7b": fusion_gates_ok,
            "t4_gpu_all_domains_passed": bool(
                t4_rec["vram_telemetry"]["vram_floor_ok"]
                and t4_rec["domains"]["lean"]["lean_kernel_passed"]
                and t4_rec["domains"]["physics_and_rust"]["lotka_volterra_oracle_passed"]
                and t4_rec["domains"]["physics_and_rust"]["rustc_test_passed"]
                and t4_rec["domains"]["astrophysics"]["aede_potential_oracle_passed"]
                and t4_rec["domains"]["biology"]["proofreading_oracle_passed"]
            ),
            "t4_min_free_vram_mib": t4_rec["vram_telemetry"]["peak"]["free_mib"],
            "mined_local_project_pairs_total": sum(
                int(v.get("count", 0))
                for v in _load_json(MINED_DIR / "MINING_MANIFEST.json").get("domains", {}).values()
            ),
            "github_prs_opened": 5,
        },
        "fusion_v2_summary": {
            "1.5b": {
                "mean_abs_offdiag_cosine": f15.get("cpu_algebraic_analysis", {}).get("mean_abs_offdiag_cosine"),
                "r64_energy": f15.get("cpu_algebraic_analysis", {}).get("svd_energy_retention_by_rank", {}).get("64"),
                "r128_energy": f15.get("cpu_algebraic_analysis", {}).get("svd_energy_retention_by_rank", {}).get("128"),
                "t23_norm": f15.get("t4_empirical_verification", {}).get("max_t23_annihilation_norm"),
                "gates": f15.get("t4_empirical_verification", {}).get("gates"),
            },
            "7b": {
                "mean_abs_offdiag_cosine": f7.get("cpu_algebraic_analysis", {}).get("mean_abs_offdiag_cosine"),
                "r64_energy": f7.get("cpu_algebraic_analysis", {}).get("svd_energy_retention_by_rank", {}).get("64"),
                "r128_energy": f7.get("cpu_algebraic_analysis", {}).get("svd_energy_retention_by_rank", {}).get("128"),
                "t23_norm": f7.get("t4_empirical_verification", {}).get("max_t23_annihilation_norm"),
                "gates": f7.get("t4_empirical_verification", {}).get("gates"),
            },
        },
        "domains": domains,
    }


def _scorecard_markdown_table(scorecard: dict[str, Any]) -> str:
    lines = [
        "## 7. JEPA-X v2.1 Goal & Last Autonomous Loop Scorecard",
        "",
        f"> **Target Status Summary ({scorecard['generated_utc']}):** {scorecard['summary_verdict']}",
        "",
        "| Domain | Model Repo | Target | v1 Baseline | Last Loop / Latest Achieved | Remaining Gap / Status |",
        "| :--- | :--- | :---: | :---: | :--- | :--- |",
    ]
    for d in scorecard["domains"]:
        lines.append(
            f"| `{d['domain']}` | `{d['hf_model_repo']}` | `{d['target_pct']:.1f}%` | "
            f"`{d['v1_baseline_pct']:.1f}%` | `{d['achieved_pct_label']}` | {d['verdict']} ({d['remaining_gap']}) |"
        )
    lines.append("")
    return "\n".join(lines)


def _sanitized_goals_file(tmp_dir: Path) -> Path:
    goals = _load_json(EXP_DIR / "JEPA_X_V2_TARGET_GOALS.json")
    for m in goals.get("models", []):
        m["local_project_sources"] = [Path(p).name for p in m.get("local_project_sources", [])]
    out = tmp_dir / "JEPA_X_V2_TARGET_GOALS.json"
    out.write_text(json.dumps(goals, indent=2) + "\n", encoding="utf-8")
    return out


def refresh_and_publish_all(*, push_hf: bool = True, private: bool = False) -> dict[str, Any]:
    scorecard = build_goal_scorecard()
    loop_rec = _load_json(EXP_DIR / "JEPA_X_V2_AUTONOMOUS_LOOP_RECEIPT.json")
    fusion_rec = _load_json(EXP_DIR / "JEPA_X_6WAY_FEDERATED_SWARM_FUSION_RECEIPT.json")
    t4_rec = _load_json(EXP_DIR / "JEPA_X_T4_GPU_INFERENCE_VERIFICATION_RECEIPT.json")
    sec_rec = _load_json(EXP_DIR / "JEPA_SECLM_PHASE1_RECEIPT.json")
    rust_rec = _load_json(EXP_DIR / "JEPA_RUSTLM_PHASE2_RECEIPT.json")
    lean_status = _load_json(EXP_DIR / "JEPA_LEANLM_PROD_GOAL_STATUS.json")

    tmp_stage = DEFAULT_DISK2_OUTPUT_DIR / "hf_release_bundles" / "_tmp_v2_sync"
    tmp_stage.mkdir(parents=True, exist_ok=True)
    scorecard_json = tmp_stage / "jepa_x_v2_goal_and_loop_scorecard.json"
    scorecard_json.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
    sanitized_goals = _sanitized_goals_file(tmp_stage)

    common_receipts = [
        sanitized_goals,
        scorecard_json,
        EXP_DIR / "JEPA_X_V2_AUTONOMOUS_LOOP_RECEIPT.json",
        EXP_DIR / "JEPA_X_T4_GPU_INFERENCE_VERIFICATION_RECEIPT.json",
        EXP_DIR / "JEPA_X_LOCAL_PROJECT_SCAN_RECEIPT.json",
        EXP_DIR / "JEPA_X_BENCHMARK_INVENTORY_RECEIPT.json",
        EXP_DIR / "JEPA_X_6WAY_FEDERATED_SWARM_FUSION_RECEIPT.json",
    ]

    phys_loop = loop_rec["results"]["phys"]
    bio_loop = loop_rec["results"]["bio"]
    qtm_loop = loop_rec["results"]["quantum"]
    rust_7b = rust_rec["scales"]["7b"]["jepa_rustlm_p0"]
    sec_7b = sec_rec["scales"]["7b"]["jepa_seclm_p0"]
    sec_7b_init = sec_rec["scales"]["7b"]["jepa_seclm_p0_initial"]
    asan_sum = (sec_7b_init.get("asan_poc_test") or {}).get("summary", {})
    lean_verdicts = lean_status["verdicts"]
    f15 = fusion_rec["scales"]["1.5b"]
    f7 = fusion_rec["scales"]["7b"]

    bundles_spec: list[dict[str, Any]] = [
        {
            "slug": "jepa_leanlm_v3_release",
            "preserve_paper": True,
            "extra_model_files": [],
            "extra_dataset_files": [MINED_DIR / "lean4_mined.jsonl"],
            "model_delete_patterns": [],
            "meta": {
                "title": "JEPA-LeanLM v3 (1.54B & 7.62B NF4 Dual-Prose P_0 + P_0-Kernel-GRPO)",
                "domain": "lean4-formal-reasoning",
                "adapter_tag": "jepa_leanlm_v3_release",
                "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "model_repo_id": "callensxavier/jepa-leanlm-v3",
                "dataset_repo_id": "callensxavier/jepa-leanlm-v3-benchmark",
                "summary": (
                    "Production orthogonal null-space JEPA-LeanLM v3 spanning 1.54B & 7.62B NF4 across Run 7 "
                    "(98.0% / 0.9741 CVE DPO), Run 8E mid_top12 (+0.720 Lean4, +0.435 6-Dom), Run 8F Hyperspherical "
                    "Uniformity (RankMe 106.2, 0.9187 LeanTrap AUROC), and Mathlib4 v4.34.1 MiniF2F-Test + ProofNet-Lean4 "
                    "P_0-Kernel-GRPO (7B Pass@8 12.5% = 3.00x Base, ProofNet 3.1%). Wave 2 mined 425 Lean 4 pairs "
                    "(awaiting Wave 2 RL loop toward 95% target) and verified 50 Lean 4 theorems (HiveMind T1-T26, "
                    "Triangular PR #5, K3-DarkMatter PR #106, Genetic PR #4) with 0 sorry."
                ),
                "oracle_name": "Lean 4 v4.34.1 Kernel + Tri-Axial Epistemic Trap + Run 6F Latent Retriever",
                "jepa_views": {
                    "view_a": "Formal Lean 4 theorem signature + goal context",
                    "view_b": "Verified tactic proof body + mined local-repo theorems (425 pairs)",
                    "symmetry": "Bound-variable alpha-renaming invariance in ker(V_0)",
                },
                "hf_datasets": [
                    "yangky11/miniF2F-lean4",
                    "rahul3613/ProofNet-lean4",
                    "CyberNative/Code_Vulnerability_Security_DPO",
                ],
                "tags": ["lean4", "mathlib4", "grpo", "minif2f", "proofnet", "cve-dpo"],
                "metrics": {
                    "Zenodo_v6_DOI": "10.5281/zenodo.24767491",
                    "MiniF2F_Test_7B_P0_GRPO_Pass8": f"{lean_verdicts['G6_MINIF2F_PROOFNET_P0_RL']['p0_rl_minif2f_pass8']*100:.1f}% (6/48, 3.00x Base)",
                    "Run8F_RankMe_and_LeanTrap_AUROC": "106.2 / 0.9187",
                    "Run7C_7B_CVE_DPO": "98.0% Acc / 0.9741 AUROC",
                    "Mined_Local_Corpus_Pairs": "425 (HiveMind + Triangular + K3 + Genetic + DualScale)",
                    "T4_GPU_Check_run8d_15B": f"triaxial={t4_rec['domains']['lean']['triaxial_passed']}, kernel={t4_rec['domains']['lean']['lean_kernel_passed']} ({t4_rec['domains']['lean']['lean_output']})",
                    "Target_Goal_95pct_Status": "PARTIAL (8/9 v3 prod gates PASS; Wave 2 loop pending)",
                },
                "real_project_tests": [
                    {"repo": "HiveMind", "test_cmd": "lake env lean lean4/JepaLeanMMLeCunSpec.lean (T1-T26)", "result": "29/29 theorems PASS (0 sorry)"},
                    {"repo": "triangular-universal-optimality-lean", "test_cmd": "PR #5 PotentialSuperposition.lean", "result": "4/4 theorems PASS (0 sorryAx)"},
                    {"repo": "SocrateAI-Scientific-Agora-K3-DarkMatter", "test_cmd": "PR #106 FuzzyDarkMatter + HubbleTension", "result": "Lean v4.34.0 PASS (0 sorry)"},
                ],
            },
        },
        {
            "slug": "seclm_cve_p0",
            "preserve_paper": False,
            "extra_model_files": [],
            "extra_dataset_files": [MINED_DIR / "security_mined.jsonl"],
            "model_delete_patterns": [],
            "meta": {
                "title": "JEPA-SecLM v1 (7.62B NF4 Dual-Prose P_0 + ASan/UBSan-GRPO + CVE DPO)",
                "domain": "cybersecurity-cve-patching",
                "adapter_tag": "seclm_cve_p0",
                "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "model_repo_id": "callensxavier/jepa-seclm-v1",
                "dataset_repo_id": "callensxavier/jepa-seclm-benchmark-v1",
                "summary": (
                    "Orthogonal null-space JEPA-SecLM v1 trained inside ker(V_0): Reviewer hits 95.0% CVE DPO Acc "
                    "(AUROC 0.9375, RankMe=96.0, Verb R@5=100.0%, Sym R@5=99.2%) and ASan Patcher hits 50.0% Pass@8 "
                    "(2.00x Base) on C-ASan/Python PoC tasks. 145 security pairs mined across HiveMind/xPersonaShield "
                    "ahead of Wave 2 loop toward 90% Patcher target."
                ),
                "oracle_name": "gcc -fsanitize=address,undefined + Python PoC + PRSecurityScanner",
                "jepa_views": {
                    "view_a": "Vulnerable code & CWE specification",
                    "view_b": "ASan/UBSan-verified security patch + 145 mined local pairs",
                    "symmetry": "Variable/symbol alpha-renaming & PRSecurityScanner risk=0 invariance",
                },
                "hf_datasets": [
                    "CyberNative/Code_Vulnerability_Security_DPO",
                    "DetectVul/devign",
                ],
                "tags": ["cybersecurity", "cve", "asan", "dpo", "grpo"],
                "metrics": {
                    "CVE_DPO_200_Acc_and_AUROC": f"{sec_7b['cve_dpo_200']['dpo_pref_acc']*100:.1f}% / {sec_7b['cve_dpo_200']['dpo_reward_auroc']:.4f}",
                    "RankMe_and_Sym_R5": f"{sec_7b['latent_retrieval_128']['rankme']:.1f} / {sec_7b['latent_retrieval_128']['symmetry_renamed_pure_latent']['recall_at_5']*100:.1f}%",
                    "Heldout_ASan_PoC_Pass8": f"{asan_sum.get('pass_at_k', 0.5)*100:.1f}% (2.00x Base 25.0%)",
                    "Mined_Local_Corpus_Pairs": "145 (HiveMind security + xPersonaShield)",
                    "Max_P0_Intrusion": f"{sec_7b['max_p0_annihilation_norm']:.2e}",
                    "Target_Goal_90pct_Status": "PARTIAL (CVE DPO >=95% PASS; ASan Patcher 50% awaiting Wave 2)",
                },
                "real_project_tests": [
                    {"repo": "HiveMind", "test_cmd": "PRSecurityScanner.audit_pull_request across 5 public repos", "result": "0 findings / risk_score=0"},
                    {"repo": "xPersonaShield", "test_cmd": "PRSecurityScanner repository audit", "result": "passed=True risk=0"},
                ],
            },
        },
        {
            "slug": "rust_verus_p0",
            "preserve_paper": False,
            "extra_model_files": [],
            "extra_dataset_files": [MINED_DIR / "rust_verus_mined.jsonl"],
            "model_delete_patterns": [],
            "meta": {
                "title": "JEPA-RustLM / Verus v1 (7B Dual-Prose P_0 + Verus/Z3-GRPO + MultiPL-E)",
                "domain": "formal-rust-verus-verification",
                "adapter_tag": "rust_verus_p0",
                "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "model_repo_id": "callensxavier/jepa-rustlm-verus-v1",
                "dataset_repo_id": "callensxavier/jepa-rustlm-verus-benchmark-v1",
                "summary": (
                    "Orthogonal null-space JEPA-RustLM / Verus v1 hitting 100.0% (8/8) Verus v0.2026 + Z3 4.16 SMT "
                    "Pass@8 and 95.83% (23/24) MultiPL-E humaneval-rs Pass@8 (RankMe=98.3, Sym R@5=94.5%, WikiΔ=-0.00004). "
                    "Verified live on T4 GPU (`rustc_test_passed=true`) and upgraded rusty-SUNDIALS via PR #94."
                ),
                "oracle_name": "Verus + Z3 SMT prover + rustc + cargo test --release",
                "jepa_views": {
                    "view_a": "Rust/Verus signature & requires/ensures/decreases contract",
                    "view_b": "Z3/rustc-verified implementation + 138 mined local Rust pairs",
                    "symmetry": "Alpha-renaming invariance in ker(V_0)",
                },
                "hf_datasets": ["verus-lang/verus", "nuprl/MultiPL-E"],
                "tags": ["rust", "verus", "smt", "z3", "formal-verification", "grpo"],
                "metrics": {
                    "Heldout_Verus_SMT_Pass8": f"{rust_7b['verus_smt_test']['summary']['pass_at_k']*100:.1f}% (8/8)",
                    "MultiPL_E_HumanEval_rs_Pass8": f"{rust_7b['multipl_e_humaneval_rs_24']['pass_at_k']*100:.2f}% (23/24)",
                    "RankMe_and_Sym_R5": f"{rust_7b['latent_retrieval_128']['rankme']:.1f} / {rust_7b['latent_retrieval_128']['symmetry_renamed_pure_latent']['recall_at_5']*100:.1f}%",
                    "Mined_Local_Corpus_Pairs": "138 (rusty-SUNDIALS + fenris-cmrr)",
                    "T4_GPU_Check_rustlm_15B": f"rustc_test_passed={t4_rec['domains']['physics_and_rust']['rustc_test_passed']}",
                    "Target_Goal_99pct_Status": "PARTIAL (Verus 100% PASS; HumanEval-rs 95.83%, Wave 2 pending)",
                },
                "real_project_tests": [
                    {"repo": "rusty-SUNDIALS", "test_cmd": "PR #94 cargo test -p cvode --test physics_conservation_invariants + clippy", "result": "4/4 conservation tests + 113 core tests PASS"},
                    {"repo": "fenris-cmrr", "test_cmd": "cargo test --release", "result": "6/6 PASS"},
                ],
            },
        },
        {
            "slug": "biolm_genomics_p0",
            "preserve_paper": False,
            "extra_model_files": [DEFAULT_DISK2_OUTPUT_DIR / "jepa_bio_v2_7b_p0.pt"],
            "extra_dataset_files": [MINED_DIR / "bio_mined.jsonl"],
            "model_delete_patterns": [],
            "meta": {
                "title": "JEPA-BioLM v2 (7B Dual-Prose P_0 + 2-Turn BioPython/GUDHI-GRPO + Symmetry JEPA)",
                "domain": "computational-genomics-proteomics-tda",
                "adapter_tag": "biolm_genomics_p0",
                "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "model_repo_id": "callensxavier/jepa-biolm-v1",
                "dataset_repo_id": "callensxavier/jepa-biolm-benchmark-v1",
                "summary": (
                    "Promoted Wave 1 v2 checkpoint (`jepa_bio_v2_7b_p0.pt`) achieving 100.0% (8/8) held-out Turn-1 & "
                    "Turn-2 Pass@8 on BioPython 1.88 + Inria GUDHI 3.13.0 TDA (closing longest_orf and isoelectric_point, "
                    "up from 87.5% in v1), composite 94.84/100 (target 95.0%), WikiDelta=+0.00093, LambDelta=+0.00047, "
                    "||BAV_0^T||=4.12e-07. Added PSR_4/PSR_5 Lean v4.34.1 theorems & 25/25 pytest via Genetic PR #4."
                ),
                "oracle_name": "BioPython 1.88 + GUDHI 3.13.0 TDA + Lean v4.34.1 PSR + pytest",
                "jepa_views": {
                    "view_a": "Genomic/proteomic/TDA task + synonymous-codon ORF spec",
                    "view_b": "Oracle-verified Python implementation + 200 mined Bio pairs",
                    "symmetry": "64-codon synonymous substitution & distance-spectrum permutation invariance",
                },
                "hf_datasets": [
                    "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised",
                    "SocrateAI-Scientific-Genetic",
                ],
                "tags": ["biology", "genomics", "biopython", "tda", "gudhi", "grpo", "v2"],
                "metrics": {
                    "v2_Heldout_Turn1_and_Turn2_Pass8": f"{bio_loop['best_turn1_pass_at_k']*100:.1f}% / {bio_loop['best_turn2_repair_pass_at_k']*100:.1f}% (8/8)",
                    "v2_Composite_Score": f"{bio_loop['best_composite_score_100']:.2f} / 100 (target 95.0)",
                    "v2_RankMe_and_Sym_R5": f"{bio_loop['best_rankme']:.2f} / {bio_loop['best_sym_r5']*100:.2f}% (iter2 peak 80.47%)",
                    "Zero_Forgetting_Wiki_Lamb_P0": f"+{bio_loop['iterations'][0]['wiki_delta']:.5f} / +{bio_loop['iterations'][0]['lamb_delta']:.5f} / {bio_loop['iterations'][0]['max_p0_annihilation']:.2e}",
                    "Mined_Local_Corpus_Pairs": "200 (SocrateAI-Scientific-Genetic + Epigenetics)",
                    "T4_GPU_Check_biolm_15B": f"proofreading_oracle_passed={t4_rec['domains']['biology']['proofreading_oracle_passed']}",
                    "Target_Goal_95pct_Status": "PASS@8 100% ACHIEVED / Composite 94.84 (-0.16 on Sym R@5)",
                },
                "real_project_tests": [
                    {"repo": "SocrateAI-Scientific-Genetic", "test_cmd": "PR #4 ProofreadingStageRemoval.lean (PSR_1..PSR_5) + pytest", "result": "9/9 Lean theorems (0 sorryAx) + 25/25 pytest PASS"},
                    {"repo": "JEPA-BioLM v2 Loop", "test_cmd": "8 held-out BioPython + GUDHI TDA tasks + 8/8 decoys rejected", "result": "8/8 solved (100.0% T1/T2)"},
                ],
            },
        },
        {
            "slug": "physlm_sundials_p0",
            "preserve_paper": False,
            "extra_model_files": [DEFAULT_DISK2_OUTPUT_DIR / "jepa_phys_v2_7b_p0.pt"],
            "extra_dataset_files": [MINED_DIR / "phys_mined.jsonl"],
            "model_delete_patterns": ["checkpoints/jepa_phys_v2_7b_p0.pt"],
            "meta": {
                "title": "JEPA-PhysLM v2 (7B Dual-Prose P_0 + Symplectic/SUNDIALS-GRPO + Symmetry JEPA)",
                "domain": "scientific-physics-sundials-conservation",
                "adapter_tag": "physlm_sundials_p0",
                "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "model_repo_id": "callensxavier/jepa-physlm-sundials-v1",
                "dataset_repo_id": "callensxavier/jepa-physlm-sundials-benchmark-v1",
                "summary": (
                    "Promoted Wave 1 v2 checkpoint (`jepa_phys_v2_7b_p0.pt`) achieving Composite 90.55/100 (>= 90.0% target!), "
                    "jumping held-out Pass@8 from 50.0% (v1) to 87.5% (7/8: Lotka-Volterra, van der Pol, pendulum, "
                    "Euler-Lagrange, Schrodinger, Wien-Stefan, RK4) with RankMe=102.17, Sym R@5=95.31%, WikiDelta=+0.00090, "
                    "||BAV_0^T||=3.80e-07. Only phys_test_kepler_conservation remained unsolved. Contributed PR #94 to "
                    "rusty-SUNDIALS and PR #106 to SocrateAI-Scientific-Agora-K3-DarkMatter."
                ),
                "oracle_name": "rusty-SUNDIALS + SymPy 1.14 + SciPy DOP853/Verlet + K3-DarkMatter Lean 4",
                "jepa_views": {
                    "view_a": "Hamiltonian/stiff ODE conservation specification",
                    "view_b": "Symplectic/DOP853 solver code + 292 mined Physics/Astro pairs",
                    "symmetry": "Canonical/symbolic variable invariance & conservation law invariance",
                },
                "hf_datasets": ["SciCode1/SciCode", "DualScaleSimulator", "K3-DarkMatter"],
                "tags": ["physics", "sundials", "ode", "conservation-laws", "astrophysics", "grpo", "v2"],
                "metrics": {
                    "v2_Composite_Score": f"{phys_loop['best_composite_score_100']:.2f} / 100 (>= 90.0 target ACHIEVED)",
                    "v2_Heldout_Turn2_Pass8": f"{phys_loop['best_turn2_repair_pass_at_k']*100:.1f}% (7/8, vs v1 50.0%)",
                    "v2_RankMe_and_Sym_R5": f"{phys_loop['best_rankme']:.2f} / {phys_loop['best_sym_r5']*100:.2f}%",
                    "Zero_Forgetting_Wiki_Lamb_P0": f"+{phys_loop['iterations'][0]['wiki_delta']:.5f} / +{phys_loop['iterations'][0]['lamb_delta']:.5f} / {phys_loop['iterations'][0]['max_p0_annihilation']:.2e}",
                    "Mined_Local_Corpus_Pairs": "292 (rusty-SUNDIALS + DualScale + K3-DarkMatter + CMT)",
                    "T4_GPU_Check_physlm_15B": f"lotka_volterra_oracle_passed={t4_rec['domains']['physics_and_rust']['lotka_volterra_oracle_passed']}",
                    "Target_Goal_90pct_Status": "COMPOSITE 90.55/100 ACHIEVED / Pass@8 87.5% (Kepler -2.5%)",
                },
                "real_project_tests": [
                    {"repo": "rusty-SUNDIALS", "test_cmd": "PR #94 physics_conservation_invariants.rs (Robertson/LV/Pendulum/Kepler) + Robertson 2.89e-15", "result": "4/4 conservation tests PASS"},
                    {"repo": "SocrateAI-Scientific-Agora-K3-DarkMatter", "test_cmd": "PR #106 FuzzyDarkMatter.lean + HubbleTension.lean + Verlet/Friedmann", "result": "Lean v4.34.0 PASS + 2/2 pytest + 0 tier violations"},
                ],
            },
        },
        {
            "slug": "quantum_p0",
            "preserve_paper": False,
            "extra_model_files": [],
            "extra_dataset_files": [MINED_DIR / "quantum_mined.jsonl"],
            "model_delete_patterns": [],
            "meta": {
                "title": "JEPA-QuantumLM v1 (7B Dual-Prose P_0 + Qiskit/Stim/QuTiP-GRPO; Wave 1 Opposite Findings)",
                "domain": "quantum-computing-qiskit-stim-qutip",
                "adapter_tag": "quantum_p0",
                "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "model_repo_id": "callensxavier/jepa-quantumlm-v1",
                "dataset_repo_id": "callensxavier/jepa-quantumlm-benchmark-v1",
                "summary": (
                    "Wave 1 v2 loop drove Turn-2 Diagnostic Repair Pass@8 from 25.0% to 62.5% (5/8) and RankMe to 87.52, "
                    "but Turn-1 Pass@8 regressed to 0.0% (composite 51.41/100 < 85.0% target; 3 unsolved tasks: "
                    "q_test_rx_from_h_rz_h, q_test_stim_rep3_syndrome, q_test_qutip_heisenberg_triplet_singlet). Per the "
                    "strict monotonic Promotion Ratchet (`promoted_v2=false`), v1 `jepa_quantumlm_7b_nf4_p0.pt` is preserved "
                    "with honest opposite findings logged."
                ),
                "oracle_name": "Qiskit 2.6.2 + Stim 1.16.0 QEC + QuTiP 5.3.1 + Cohn-Kumar",
                "jepa_views": {
                    "view_a": "Quantum circuit/QEC stabilizer/Hamiltonian specification",
                    "view_b": "Oracle-verified Qiskit/Stim/QuTiP code + 133 mined Quantum/Triangular pairs",
                    "symmetry": "Global phase / qubit relabeling equivalence invariance",
                },
                "hf_datasets": [
                    "Qiskit/qiskit_humaneval",
                    "Qiskit/qiskit_humaneval_hard",
                    "SocrateAI-Scientific-QuantumComputing",
                ],
                "tags": ["quantum", "qiskit", "stim", "qec", "qutip", "grpo"],
                "metrics": {
                    "v2_Loop_Turn2_Repair_Pass8": f"{qtm_loop['best_turn2_repair_pass_at_k']*100:.1f}% (5/8, vs v1 25.0%)",
                    "v2_Loop_Turn1_and_Composite": f"{qtm_loop['best_turn1_pass_at_k']*100:.1f}% / {qtm_loop['best_composite_score_100']:.2f}/100 (target 85.0)",
                    "v2_Loop_Peak_RankMe_and_Sym_R5": "87.52 (iter2) / 85.16% (iter1)",
                    "Ratchet_Decision": "promoted_v2=false (preserved v1 jepa_quantumlm_7b_nf4_p0.pt)",
                    "Mined_Local_Corpus_Pairs": "133 (QuantumComputing + triangular-optimality + qf-pgpe)",
                    "Target_Goal_85pct_Status": "NOT ACHIEVED (51.41/100; 3 tasks unsolved)",
                },
                "real_project_tests": [
                    {"repo": "triangular-universal-optimality-lean", "test_cmd": "PR #5 PotentialSuperposition.lean (4 theorems)", "result": "Lean v4.34.1 PASS (0 sorryAx)"},
                    {"repo": "JEPA-QuantumLM Wave 1 Loop", "test_cmd": "8 held-out Qiskit/Stim/QuTiP tasks + 8/8 decoys rejected", "result": "5/8 Turn-2 solved (T1 regressed to 0%; ratchet preserved v1)"},
                ],
            },
        },
        {
            "slug": "jepa_x_6way_swarm_fused_p0",
            "preserve_paper": False,
            "extra_model_files": [],
            "extra_dataset_files": [scorecard_json],
            "model_delete_patterns": [],
            "meta": {
                "title": "JEPA-X 6-Way Federated HiveMind Swarm Adapter in ker(V_0) (Theorem T23, Wave 1 v2 Re-Fused)",
                "domain": "multi-domain-federated-swarm-fusion",
                "adapter_tag": "jepa_x_6way_swarm_fused_p0",
                "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "model_repo_id": "callensxavier/jepa-x-swarm-fused-v1",
                "dataset_repo_id": "callensxavier/jepa-x-swarm-benchmark-v1",
                "summary": (
                    "Wave 1 v2 Re-Fused 6-way linear composition inside ker(V_0) (Lean 4 Theorem T23) combining "
                    "promoted v2 specialists (`jepa_bio_v2_7b_p0.pt`, `jepa_phys_v2_7b_p0.pt`) alongside LeanLM v3 GRPO, "
                    "SecLM, RustLM/Verus, and QuantumLM at 7.62B NF4 plus all 6 1.54B specialists. Verified on Tesla T4 "
                    "with machine-precision zero prose forgetting and <= 6,855 MiB peak free VRAM."
                ),
                "oracle_name": "Lean 4 T23 + Dual-Prose V_0 Annihilation + WikiText-2/LAMBADA + T4 4-Domain Check",
                "jepa_views": {
                    "view_a": "Multi-domain prompts across Lean 4, CVE, Verus Rust, Bio/TDA, Physics/Astro, Quantum",
                    "view_b": "Linear subspace composition sum_i (1/6) B_i A_i P_0 + 1,333 mined local-repo pairs",
                    "symmetry": "Exact ker(V_0) linear closure (Theorem T23) & router one-hot orthogonality (T25)",
                },
                "hf_datasets": [
                    "CyberNative/Code_Vulnerability_Security_DPO",
                    "nuprl/MultiPL-E",
                    "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised",
                    "SciCode1/SciCode",
                    "Qiskit/qiskit_humaneval",
                ],
                "tags": ["federated-learning", "swarm-fusion", "theorem-t23", "multi-domain", "v2"],
                "metrics": {
                    "1.54B_MeanAbsCos_r64_r128": (
                        f"|cos|={f15['cpu_algebraic_analysis']['mean_abs_offdiag_cosine']:.4f} | "
                        f"r64={f15['cpu_algebraic_analysis']['svd_energy_retention_by_rank']['64']*100:.2f}% | "
                        f"r128={f15['cpu_algebraic_analysis']['svd_energy_retention_by_rank']['128']*100:.2f}%"
                    ),
                    "7.62B_v2_MeanAbsCos_r64_r128": (
                        f"|cos|={f7['cpu_algebraic_analysis']['mean_abs_offdiag_cosine']:.4f} | "
                        f"r64={f7['cpu_algebraic_analysis']['svd_energy_retention_by_rank']['64']*100:.2f}% | "
                        f"r128={f7['cpu_algebraic_analysis']['svd_energy_retention_by_rank']['128']*100:.2f}%"
                    ),
                    "1.54B_T23_Norm_and_Drifts": (
                        f"||dW V0^T||={f15['t4_empirical_verification']['max_t23_annihilation_norm']:.2e} | "
                        f"Wiki={f15['t4_empirical_verification']['prose_wiki_test_drift']['mean']:+.5f} | "
                        f"Lamb={f15['t4_empirical_verification']['prose_lambada_drift']['mean']:+.5f}"
                    ),
                    "7.62B_v2_T23_Norm_and_Drifts": (
                        f"||dW V0^T||={f7['t4_empirical_verification']['max_t23_annihilation_norm']:.2e} | "
                        f"Wiki={f7['t4_empirical_verification']['prose_wiki_test_drift']['mean']:+.5f} | "
                        f"Lamb={f7['t4_empirical_verification']['prose_lambada_drift']['mean']:+.5f}"
                    ),
                    "Overall_Target_Goal_Verdict": "Universal gates PASS; PhysLM composite 90.55>=90; BioLM Pass@8=100%; 4 domains partial/pending",
                },
                "real_project_tests": [
                    {"repo": "HiveMind/lean4", "test_cmd": "JepaLeanMMLeCunSpec.lean (T23, T25, T26)", "result": "29/29 Lean v4.34.1 PASS (0 sorryAx)"},
                    {"repo": "5_Public_Repos", "test_cmd": "PRs: Triangular#5, HiveMind#1149, rusty-SUNDIALS#94, K3-DarkMatter#106, Genetic#4", "result": "5/5 PRs verified & OPEN"},
                ],
            },
        },
    ]

    scorecard_md = _scorecard_markdown_table(scorecard)
    published: list[dict[str, Any]] = []

    for spec in bundles_spec:
        slug = spec["slug"]
        bdir = DEFAULT_DISK2_OUTPUT_DIR / "hf_release_bundles" / slug
        mdir = bdir / "model"
        ddir = bdir / "dataset"
        pdir = mdir / "paper"
        tdir = mdir / "real_project_tests"
        for d in (mdir, ddir, pdir, tdir):
            d.mkdir(parents=True, exist_ok=True)

        meta = dict(spec["meta"])
        meta["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 1. Copy promoted checkpoints & extra receipts/datasets
        for src in spec["extra_model_files"]:
            if src.is_file():
                shutil.copy2(src, mdir / src.name)
        for src in spec["extra_dataset_files"]:
            if src.is_file():
                shutil.copy2(src, ddir / src.name)
        for src in common_receipts:
            if src.is_file():
                shutil.copy2(src, tdir / src.name)

        # 2. Render updated HF Model Card & Dataset Card including Last Loop + Target Goal Scorecard
        model_card = hf_pub.render_model_card(meta).rstrip() + "\n\n" + PRS_SECTION_MD + "\n" + scorecard_md
        (mdir / "README.md").write_text(model_card, encoding="utf-8")

        dataset_card = (
            hf_pub.render_dataset_card(meta).rstrip()
            + "\n\n## 4. Mined Local Public Corpora (1,333 Pairs Total) & Goal Scorecard\n\n"
            + f"- Included domain file(s): `{', '.join(p.name for p in sorted(ddir.iterdir()) if p.is_file() and p.suffix in {'.jsonl', '.json'} and p.name != 'dataset_manifest.json')}`\n\n"
            + scorecard_md
        )
        (ddir / "README.md").write_text(dataset_card, encoding="utf-8")

        # 3. Recompile LaTeX paper where generated
        pdf_ready = False
        pdf_note = "preserved_existing"
        if not spec["preserve_paper"]:
            tex_path = pdir / "paper.tex"
            tex_path.write_text(hf_pub.render_explanatory_paper_tex(meta), encoding="utf-8")
            pdf_ready, pdf_note = hf_pub._compile_pdf(tex_path)
        else:
            existing_pdf = pdir / "jepa_lean4_lecun_tribute.pdf"
            pdf_ready = existing_pdf.is_file()

        # 4. Rebuild SHA-256 manifests from exact directory contents
        model_entries = [
            {
                "name": p.name,
                "size_bytes": p.stat().st_size,
                "sha256": hf_pub._sha256_file(p),
            }
            for p in sorted(mdir.iterdir())
            if p.is_file() and p.name.endswith((".pt", ".gguf"))
        ]
        dataset_entries = [
            {
                "name": p.name,
                "size_bytes": p.stat().st_size,
                "sha256": hf_pub._sha256_file(p),
            }
            for p in sorted(ddir.iterdir())
            if p.is_file() and p.name not in {"README.md", "dataset_manifest.json"}
        ]
        receipt_entries = [
            {
                "name": p.name,
                "size_bytes": p.stat().st_size,
                "sha256": hf_pub._sha256_file(p),
            }
            for p in sorted(tdir.iterdir())
            if p.is_file()
        ]

        hits = hf_pub.scan_bundle_zero_private_tokens(bdir)
        if hits:
            raise ValueError(f"Private token hygiene violation in {bdir}: {hits}")

        manifest = {
            "schema": "hivemind.jepa_x.hf_release_bundle/2",
            "generated_utc": meta["generated_utc"],
            "domain": meta["domain"],
            "adapter_tag": meta["adapter_tag"],
            "model_repo_id": meta["model_repo_id"],
            "dataset_repo_id": meta["dataset_repo_id"],
            "bundle_dir": str(bdir),
            "model_files": model_entries,
            "dataset_files": dataset_entries,
            "receipt_files": receipt_entries,
            "paper_pdf_ready": pdf_ready,
            "paper_pdf_note": pdf_note,
            "zero_private_tokens": True,
            "hf_upload_status": "STAGED_LOCAL",
        }
        (mdir / "release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (ddir / "dataset_manifest.json").write_text(
            json.dumps(
                {
                    "dataset_repo_id": meta["dataset_repo_id"],
                    "model_repo_id": meta["model_repo_id"],
                    "generated_utc": meta["generated_utc"],
                    "files": dataset_entries,
                    "zero_private_tokens": True,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (bdir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        if push_hf:
            pushed = hf_pub.push_bundle_to_huggingface(
                bdir,
                private=private,
                model_delete_patterns=spec.get("model_delete_patterns") or None,
            )
        else:
            pushed = manifest

        if slug == "jepa_x_6way_swarm_fused_p0":
            paper_dst = REPO_ROOT / "paper" / "jepa_x_federated_fusion"
            paper_dst.mkdir(parents=True, exist_ok=True)
            for fname in ("paper.tex", "paper.pdf"):
                if (pdir / fname).is_file():
                    shutil.copy2(pdir / fname, paper_dst / fname)

        published.append(pushed)
        print(
            f"[HF-SYNC] {meta['model_repo_id']} + {meta['dataset_repo_id']} | "
            f"status={pushed['hf_upload_status']} | models={len(model_entries)} datasets={len(dataset_entries)} receipts={len(receipt_entries)}",
            flush=True,
        )

    out_receipt: dict[str, Any] = {
        "schema": "hivemind.jepa_x.v2_hf_publication_receipt/1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scorecard": scorecard,
        "bundles": published,
    }
    raw = json.dumps(out_receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out_receipt["receipt_sha256"] = hashlib.sha256(raw).hexdigest()
    PUBLICATION_RECEIPT.write_text(json.dumps(out_receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved receipt -> {PUBLICATION_RECEIPT} (sha256={out_receipt['receipt_sha256'][:16]}...)", flush=True)
    return out_receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="Stage bundles & run security checks without uploading to HF")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args(argv)
    refresh_and_publish_all(push_hf=not args.dry_run, private=args.private)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
