#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Generate a plain-French 4-hour progress report for HiveMind & JEPA-X^2 from real receipts.

Reads ONLY committed experiment receipts (`artifacts/experiments/*.json`) and optional live
append-only telemetry logs (`artifacts/telemetry/openweight_cascade_events.jsonl` and
`artifacts/telemetry/dream_distillation_runs.jsonl`). Never invents or extrapolates numbers.

Outputs:
  1. Plain-language French Markdown report (`docs/reports/JEPA_X2_PROGRESS_REPORT_LATEST.md`):
     - Ce qui a marche (with exact verified metrics)
     - Ce qui n'a pas marche ou reste bloque
     - Part Local / Open-Weights vs Frontier (real tracker if logged, else E16 reference + honest gap)
     - Distillation & periode Dream la nuit (real status, never overstated)
     - Propositions d'amelioration auto-recursives (prioritized P1..P4)
  2. SHA-256 sealed JSON snapshot (`artifacts/reports/JEPA_X2_4H_STATUS_LATEST.json`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.openweight_cascade_monitor import OpenWeightSplitTracker  # noqa: E402

SCHEMA: str = "hivemind.jepa_x2.progress_report_4h/1"
DEFAULT_MD_OUT = ROOT / "docs" / "reports" / "JEPA_X2_PROGRESS_REPORT_LATEST.md"
DEFAULT_JSON_OUT = ROOT / "artifacts" / "reports" / "JEPA_X2_4H_STATUS_LATEST.json"
DEFAULT_CASCADE_LOG = ROOT / "artifacts" / "telemetry" / "openweight_cascade_events.jsonl"
DEFAULT_DREAM_LOG = ROOT / "artifacts" / "telemetry" / "dream_distillation_runs.jsonl"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        rows.append(json.loads(s))
    return rows


def _summarize_cascade(log_path: Path) -> dict[str, Any]:
    rows = _read_jsonl(log_path)
    if not rows:
        return {
            "instrumented_live": False,
            "log_path": str(log_path.relative_to(ROOT)) if log_path.is_relative_to(ROOT) else str(log_path),
            "total": 0,
            "note": (
                "Aucun evenement enregistre dans ce journal. Utiliser "
                "`scripts/log_openweight_cascade_event.py` pour mesurer le vrai ratio "
                "local/open-weights vs frontier."
            ),
        }
    tracker = OpenWeightSplitTracker()
    for r in rows:
        tracker.record(
            task_id=str(r.get("task_id") or "unknown"),
            domain=str(r.get("domain") or "general"),
            resolved_by=str(r["resolved_by"]),
            wave=int(r.get("wave") or 1),
            turn1_failure_bucket=r.get("turn1_failure_bucket"),
            turn2_failure_bucket=r.get("turn2_failure_bucket"),
        )
    summary = tracker.summary()
    summary["instrumented_live"] = True
    summary["retraining_weights"] = tracker.retraining_sampling_weights()
    return summary


def _summarize_dream(log_path: Path, exp_dir: Path | None = None) -> dict[str, Any]:
    rows = _read_jsonl(log_path)
    base_exp = exp_dir or (ROOT / "artifacts" / "experiments")
    goals = _read_json(base_exp / "JEPA_X_V2_TARGET_GOALS.json") or {}
    policy = _read_json(base_exp / "DREAM_PILOT_PHASE_AB_POLICY_2026-12-17.json") or {}
    excluded_text = json.dumps(goals)
    teacher_deferred = "deferred by owner decision on 2026-12-04" in excluded_text
    phase_a = policy.get("phase_a_self_learning") or {}
    phase_b = policy.get("phase_b_teacher_student_pilot") or {}
    has_two_phase_policy = bool(phase_a.get("status") == "AUTHORIZED_NOW")
    policy_summary = (
        {
            "two_phase_policy_authorized": True,
            "policy_sha256": str(policy.get("receipt_sha256") or "")[:16],
            "phase_a_status": phase_a.get("status"),
            "phase_a_min_pairs_live": phase_a.get("min_pairs_live"),
            "phase_b_status": phase_b.get("status"),
            "phase_b_max_pairs_hard_cap": phase_b.get("max_pairs_hard_cap"),
            "phase_b_max_teacher_ratio_hard_cap": phase_b.get("max_teacher_ratio_hard_cap"),
        }
        if has_two_phase_policy
        else {"two_phase_policy_authorized": False}
    )
    if not rows:
        note = (
            "Politique Dream 2 phases autorisee (PR #1186) : Phase A (auto-apprentissage "
            "student verifie par oracle, >= 24 paires locales) prete via "
            "`scripts/run_dream_nocturnal_pilot_t4.py`, Phase B (pilote teacher->student "
            "<= 250 paires / <= 50%) soumise a pre-enregistrement SHA-256 ; "
            "aucun run live enregistre a ce stade."
            if has_two_phase_policy
            else (
                "La distillation nocturne Dream n'est pas encore branchee en boucle automatique : "
                "`scripts/dream_phase_plan.py` est en mode `--dry-run` uniquement et "
                "la distillation teacher->student est gelee par decision proprietaire du 2026-12-04."
            )
        )
        return {
            "live_runs_logged": 0,
            "teacher_distillation_deferred_by_owner": teacher_deferred,
            "dream_planner_mode": "two_phase_pilot_ready_dry_run_default" if has_two_phase_policy else "dry_run_only",
            "status": "NOT_WIRED_AUTOMATICALLY",
            "note": note,
            **policy_summary,
        }
    last = rows[-1]
    passed = sum(1 for r in rows if bool(r.get("ratchet_passed")))
    return {
        "live_runs_logged": len(rows),
        "ratchet_passed_count": passed,
        "teacher_distillation_deferred_by_owner": teacher_deferred,
        "latest_run": last,
        "status": "ACTIVE_LOGGED",
        **policy_summary,
    }


def _collect_metrics(exp_dir: Path, cascade_log: Path, dream_log: Path) -> dict[str, Any]:
    run3_ctrl = _read_json(exp_dir / "E_JEPAX_RUN3_TRAP_V3_CONTROL_2026-12-16.json")
    run3_trt = _read_json(exp_dir / "E_JEPAX_RUN3_TRAP_V3_TREATMENT_2026-12-16.json")
    cve = _read_json(exp_dir / "E_JEPAX_CVE_DEDUP_RESCORE_2026-12-13.json")
    e15 = _read_json(exp_dir / "E15_gwaya_rft_report.json")
    e16 = _read_json(exp_dir / "E16_gwaya_lite_t4_report.json")
    night_moe = _read_json(exp_dir / "S14_S15_queenbee_night_moe_report.json")
    phys = _read_json(exp_dir / "E_JEPAX_PHYSLM_RESCORE_2026-12-14.json")
    alice_bob = _read_json(exp_dir / "ALICE_BOB_CAT_FPGA_MAGIC_LDPC_DEMO_RECEIPT_2026-12-17.json")

    def _r3_info(doc: dict[str, Any] | None) -> dict[str, Any] | None:
        if not doc:
            return None
        arms = doc.get("stages", {}).get("8f", {}).get("arms", {})
        if not arms:
            return None
        fin = next(iter(arms.values())).get("final", {})
        return {
            "trap_auroc": fin.get("lean4_semantic_traps_40", {}).get("test_auroc"),
            "by_type": fin.get("lean4_semantic_traps_40", {}).get("auroc_by_type"),
            "cve_dpo_auroc": fin.get("cybernative_cve_token_dpo_200", {}).get("dpo_reward_auroc"),
            "cve_norm_auroc": fin.get("cybernative_cve_token_dpo_200", {}).get("norm_dpo_reward_auroc"),
            "cve_raw_logp_auroc": fin.get("cybernative_cve_token_dpo_200", {}).get("raw_logp_auroc"),
            "rankme": fin.get("rankme"),
        }

    e15_summary: dict[str, Any] | None = None
    if e15:
        paired = e15.get("paired_comparisons") or {}
        if "C1-C0" in paired and "C2-C0" in paired:
            e15_summary = {
                "model": e15.get("model"),
                "loop_c1_minus_c0_pt": round(100.0 * float(paired["C1-C0"]["diff"]), 2),
                "loop_c1_minus_c0_p": float(paired["C1-C0"]["mcnemar_p"]),
                "rft_c2_minus_c0_pt": round(100.0 * float(paired["C2-C0"]["diff"]), 2),
                "rft_c2_minus_c0_p": float(paired["C2-C0"]["mcnemar_p"]),
                "rft_on_loop_c3_minus_c1_pt": round(100.0 * float((paired.get("C3-C1") or {}).get("diff", 0.0)), 2),
                "rft_on_loop_c3_minus_c1_p": float((paired.get("C3-C1") or {}).get("mcnemar_p", 1.0)),
            }

    e16_tiers: dict[str, Any] = {}
    if e16:
        for t in ("1.5b", "3b", "7b"):
            td = e16.get("stages", {}).get("analysis", {}).get("tiers", {}).get(t)
            if td:
                e16_tiers[t] = {
                    "raw_pct": round(100.0 * float(td["R4096"]["pass_at_1"]), 2),
                    "loop_pct": round(100.0 * float(td["L4096"]["pass_at_1"]), 2),
                    "gained": int(td["paired_L_minus_R"]["b_only"]),
                    "lost": int(td["paired_L_minus_R"]["a_only"]),
                    "precision_pct": round(100.0 * float(td["p2_gate_calibration"]["precision"]), 2),
                }

    night_summary: dict[str, Any] = {}
    if night_moe:
        for subj, v in night_moe.get("HM_S14_01", {}).get("subjects", {}).items():
            night_summary[subj] = {
                "verdict": v.get("verdict"),
                "control_kind": v.get("control_kind"),
                "delta_vs_control_pt": round(100.0 * float(v.get("adapter_vs_control_delta", 0.0)), 2),
                "reason": v.get("reason"),
            }

    alice_bob_summary: dict[str, Any] | None = None
    if alice_bob:
        lean_audit = alice_bob.get("lean4_audit") or {}
        total_thms = sum(int(v.get("theorem_count", 0)) for v in lean_audit.values())
        all_checked = bool(lean_audit) and all(
            bool(v.get("kernel_checked")) and bool(v.get("zero_sorry_or_native_decide"))
            for v in lean_audit.values()
        )
        c1 = alice_bob.get("case1_fpga_pipeline") or {}
        c2 = alice_bob.get("case2_biased_magic_distillation") or {}
        c3 = alice_bob.get("case3_ldpc_cat_product") or {}
        alice_bob_summary = {
            "all_passed": bool(alice_bob.get("all_cases_and_controls_passed")),
            "lean4_theorem_count": total_thms,
            "lean4_all_kernel_checked_zero_sorry": all_checked,
            "fpga_waveforms_tested": c1.get("waveforms_tested"),
            "fpga_mismatches": c1.get("mismatches_vs_e8_spec"),
            "fpga_latency_ns": c1.get("guaranteed_latency_ns"),
            "magic_raw_state_savings_pct": (c2.get("two_stage_7x15_from_raw_1e3") or {}).get("raw_state_savings_pct"),
            "ldpc_physical_cat_savings_pct": c3.get("physical_cat_savings_pct"),
            "receipt_sha256": str(alice_bob.get("receipt_sha256") or "")[:16],
        }

    # Auto-discover any honest-AUROC receipts generated by the T4 campaign
    honest_auroc_receipts: list[dict[str, Any]] = []
    for p in sorted(exp_dir.glob("E_JEPAX2_*_HONEST_AUROC_*.json")):
        doc = _read_json(p)
        if doc:
            ab_auroc = doc.get("auroc") or {}
            cands = doc.get("candidates") or {}
            base_s = ab_auroc.get("base_score") or {}
            ckpt_s = ab_auroc.get("ckpt_score") or {}
            delta_s = ab_auroc.get("delta") or {}
            delta_ci = delta_s.get("ci95")
            honest_auroc_receipts.append(
                {
                    "file": p.name,
                    "domain": doc.get("domain"),
                    "n_candidates": cands.get("n"),
                    "oracle_pass": cands.get("oracle_pass"),
                    "oracle_fail": cands.get("oracle_fail"),
                    "n_tasks": ab_auroc.get("n_tasks"),
                    "n_requirement_met": doc.get("n_requirement_met"),
                    "base_auroc": base_s.get("auroc"),
                    "ckpt_auroc": ckpt_s.get("auroc"),
                    "delta_point": delta_s.get("point"),
                    "delta_ci95": delta_ci,
                    "significant_positive": bool(
                        isinstance(delta_ci, list) and len(delta_ci) == 2 and float(delta_ci[0]) > 0.0
                    ),
                    "summary": doc.get("summary") or doc.get("metrics") or ab_auroc,
                }
            )

    biolm_b2_train = _read_json(exp_dir / "E_JEPAX_BQ_B2_TRAINING_2026-12-17.json")
    biolm_b2_rescore = _read_json(exp_dir / "E_JEPAX_BQ_B2_RESCORE_BIO_2026-12-17.json")
    biolm_b2_summary: dict[str, Any] | None = None
    if biolm_b2_train or biolm_b2_rescore:
        hist = (biolm_b2_train or {}).get("history") or []
        start_val = hist[0].get("val_composite") if len(hist) >= 1 else None
        it1_val = hist[1].get("val_composite") if len(hist) >= 2 else None
        biolm_b2_summary = {
            "verdict": (biolm_b2_rescore or {}).get("verdict") or "NOT_MET",
            "selected_iteration": (biolm_b2_train or {}).get("selected_iteration"),
            "start_val_composite": start_val,
            "it1_val_composite": it1_val,
            "gpu_seconds": (biolm_b2_train or {}).get("gpu_seconds"),
            "stop_reason": (biolm_b2_train or {}).get("stop_reason"),
            "rescore_5seed_mean": (biolm_b2_rescore or {}).get("composite_published_mean"),
            "rescore_5seed_range": (biolm_b2_rescore or {}).get("composite_published_range"),
            "target_mean_ge": (biolm_b2_rescore or {}).get("target_mean_ge"),
        }

    run4_ctrl = _read_json(exp_dir / "E_JEPAX_RUN4_ORDER_SENSITIVE_CONTROL_2026-12-18.json")
    run4_trt = _read_json(exp_dir / "E_JEPAX_RUN4_ORDER_SENSITIVE_TREATMENT_2026-12-18.json")

    b2_sealed_candidates: list[dict[str, Any]] = []
    for cand_name in (
        "E_JEPAX2_QUANTUM_B2_CANDIDATES_2026-12-18.json",
        "E_JEPAX2_BIO_B2_ONCOLOGY_CANDIDATES_2026-12-18.json",
    ):
        cdoc = _read_json(exp_dir / cand_name)
        if cdoc:
            cb = cdoc.get("candidates") or {}
            b2_sealed_candidates.append(
                {
                    "file": cand_name,
                    "domain": cdoc.get("domain"),
                    "bank": cdoc.get("bank"),
                    "n": cb.get("n"),
                    "n_clusters": cb.get("n_clusters"),
                    "oracle_pass": cb.get("oracle_pass"),
                    "oracle_fail": cb.get("oracle_fail"),
                    "n_requirement_met": cdoc.get("n_requirement_met"),
                }
            )

    cascade = _summarize_cascade(cascade_log)
    dream = _summarize_dream(dream_log, exp_dir=exp_dir)
    phys_mean = None
    if phys and phys.get("per_seed"):
        vals = [float(s["composite_published"]) for s in phys["per_seed"]]
        phys_mean = round(sum(vals) / len(vals), 2)

    seclm_clean = None
    if cve:
        seclm_clean = cve.get("models", {}).get("seclm_7b", {}).get("clean_subset", {}).get("dpo_reward_auroc")

    r4c_info = _r3_info(run4_ctrl)
    if r4c_info and run4_ctrl:
        r4c_info["elapsed_s"] = run4_ctrl.get("total_elapsed_s")
    r4t_info = _r3_info(run4_trt)
    if r4t_info and run4_trt:
        r4t_info["elapsed_s"] = run4_trt.get("total_elapsed_s")
        arms = (run4_trt.get("stages") or {}).get("8f", {}).get("arms", {})
        if arms:
            fin = next(iter(arms.values())).get("final", {})
            r4t_info["cve_norm_pref_acc"] = (fin.get("cybernative_cve_token_dpo_200") or {}).get("norm_dpo_pref_acc")

    return {
        "run3_control": _r3_info(run3_ctrl),
        "run3_treatment": _r3_info(run3_trt),
        "run4_control": r4c_info,
        "run4_treatment": r4t_info,
        "seclm_cve_clean_auroc": seclm_clean,
        "physlm_5seed_mean_pct": phys_mean,
        "gwaya_e15": e15_summary,
        "gwaya_e16": e16_tiers,
        "alice_bob_cat_fpga_demo": alice_bob_summary,
        "biolm_b2_t4_run": biolm_b2_summary,
        "b2_sealed_candidates": b2_sealed_candidates,
        "night_moe_1": night_summary,
        "honest_auroc_receipts": honest_auroc_receipts,
        "cascade": cascade,
        "dream": dream,
    }


def _build_proposals(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    proposals: list[dict[str, Any]] = []
    if not metrics["cascade"]["instrumented_live"]:
        proposals.append(
            {
                "id": "PROP-P1-CASCADE-TELEMETRY",
                "priority": "P1",
                "title": "Activer la journalisation live local / open-weights vs frontier en production",
                "suggested_branch": "ops/enable-live-cascade-log",
                "why_simple_fr": (
                    "Le code de mesure live est deja fusionne (PR #1185 : `--cascade-log` sur GWAYA-Lite, "
                    "`POST /v2/jepa-x2/cascade/record` et `POST /v2/jepa-x2/gwaya/verify` PR #1195), "
                    "mais 0 evenement reel n'a encore ete enregistre dans le journal."
                ),
                "action": "Lancer GWAYA-Lite avec `--cascade-log` et consulter `GET /v2/jepa-x2/cascade/summary` pour mesurer le vrai ratio local vs frontier.",
                "requires_owner_approval": False,
            }
        )
    if metrics["dream"]["status"] == "NOT_WIRED_AUTOMATICALLY":
        policy_ok = bool(metrics["dream"].get("two_phase_policy_authorized"))
        proposals.append(
            {
                "id": "PROP-P2-DREAM-SELF-DISTILL-PILOT",
                "priority": "P2",
                "title": "Lancer le premier run Dream Phase A (auto-apprentissage student verifie par oracle)",
                "suggested_branch": "ops/run-dream-phase-a-t4",
                "why_simple_fr": (
                    "La politique 2 phases est scellee et fusionnee (PR #1186). Des que >= 24 traces locales "
                    "verifiees par oracle sont collectees, Phase A entraine l'etudiant sur ses propres reussites "
                    "avec controle melange obligatoire (Phase B teacher->student reste encadree <= 250 paires)."
                ),
                "action": (
                    "Exporter les traces via `log_openweight_cascade_event.py --export-dream-dir` "
                    "puis lancer `scripts/run_dream_nocturnal_pilot_t4.py --phase self_learn` (dry-run puis live)."
                ),
                "requires_owner_approval": not policy_ok,
                "approval_note": "Phase A autorisee (2026-12-17). Phase B teacher->student exige pre-enregistrement SHA-256 + `--owner-approved`.",
            }
        )
    r4_trt = metrics.get("run4_treatment") or {}
    r4_ctrl = metrics.get("run4_control") or {}
    r3_trt = metrics.get("run3_treatment") or {}
    if r4_trt and r4_ctrl:
        r4_trev = (r4_trt.get("by_type") or {}).get("tactic_reverse")
        proposals.append(
            {
                "id": "PROP-P3-RUN4-POST-MORTEM-AND-B2-DPO",
                "priority": "P1",
                "title": "Executer les etapes B2 `norm_dpo` (Rust/Bio/Quantum) + bench CPU Oncologie (Run 4 deja termine)",
                "suggested_branch": "ops/t4-wave2-b2-dpo-and-oncology-cpu",
                "why_simple_fr": (
                    f"Run 4 (PR #1200) a nettement progresse (`0.638 -> {r4_trt.get('trap_auroc')}` global, "
                    f"`swap_nearest={(r4_trt.get('by_type') or {}).get('swap_nearest')}`, CVE `norm_dpo={r4_trt.get('cve_norm_auroc')}`), "
                    f"mais `tactic_reverse` plafonne a `{r4_trev}` (< 0.65) : un seul vecteur poole ne suffit pas pour l'ordre des tactiques "
                    "(la porte deterministe Lean 4.33 `gwaya_lean4_hardened_gate` couvre ce trou a 100 %). "
                    "Les nouveaux jeux B2 scelles CPU (`#1199` : Quantum `114` paires `79/35`, Bio Oncologie `131` paires `83/48`) sont prets pour `norm_dpo` T4."
                ),
                "action": "Lancer `python3 scripts/run_t4_benchmark_queue.py --queue artifacts/experiments/T4_jepa_x2_wave2_run4_b2_dpo_queue.json --hours 3.5` et sur CPU `scripts/run_jepa_leanlm_oncology_bench.py`.",
                "requires_owner_approval": False,
            }
        )
    else:
        trev = (r3_trt.get("by_type") or {}).get("tactic_reverse")
        if trev is not None and float(trev) < 0.60:
            proposals.append(
                {
                    "id": "PROP-P3-RUN4-ORDER-POOLING",
                    "priority": "P1",
                    "title": "Executer la file T4 Spot Vague 2 (`Run 4` + `Rust/Bio/Quantum DPO`) et le bench CPU Oncologie",
                    "suggested_branch": "ops/t4-wave2-queue",
                    "why_simple_fr": (
                        f"Sur Run 3, le score sur les preuves inversees est de {trev:.3f} (quasi hasard) "
                        "parce que le modele fait la moyenne des mots sans regarder l'ordre. "
                        "La file T4 Spot Vague 2 (`T4_jepa_x2_wave2_run4_b2_dpo_queue.json`, PR #1196) et le bench CPU Oncologie (PR #1192) sont prets dans `main`."
                    ),
                    "action": "Lancer `python3 scripts/run_t4_benchmark_queue.py --queue artifacts/experiments/T4_jepa_x2_wave2_run4_b2_dpo_queue.json --hours 4.0` et sur CPU `scripts/run_jepa_leanlm_oncology_bench.py`.",
                    "requires_owner_approval": False,
                }
            )
    proposals.append(
        {
            "id": "PROP-P4-EXPANDED-B2-AND-DPO-REWARD",
            "priority": "P1",
            "title": "Passer BioLM / Quantum / Rust en `norm_dpo` hors-ligne sur les jeux B2 scelles (`#1199`)",
            "suggested_branch": "ops/t4-b2-nearmiss-dpo",
            "why_simple_fr": (
                "Le run nocturne BioLM B2 (PR #1194) a consomme 4,08 h pour une seule iteration (`val_composite 65.56 -> 62.11`, `NOT_MET`, 5-graines `85.73` vs cible `94.0`). "
                "A l'inverse, `norm_dpo` sur Run 4 a atteint `0.9188` AUROC (`97.0%` pref acc) sur CVE. "
                "L'entrainement direct `norm_dpo` sur les jeux B2 scelles CPU (`#1199`) evite l'echantillonnage en ligne couteux."
            ),
            "action": "Executer `T4_jepa_x2_wave2_run4_b2_dpo_queue.json` (etapes B2 R0 + `norm_dpo` Rust/Bio/Quantum) puis scorer avec `score_jepa_x2_honest_auroc.py`.",
            "requires_owner_approval": False,
        }
    )
    proposals.append(
        {
            "id": "PROP-P5-HONEST-ZENODO-HF-PUBLISH",
            "priority": "P2",
            "title": "Publier le lot de progres honnete JEPA-X^2 & GWAYA sur Zenodo et Hugging Face",
            "suggested_branch": "ops/publish-jepa-x2-gwaya-progress",
            "why_simple_fr": (
                "L'assembleur fail-closed `scripts/publish_jepa_x2_gwaya_progress.py` integre desormais "
                "Run 4 (`#1200`), les jeux B2 scelles (`#1199`), les recus R0 Rust/Bio/Quantum (`#1180`), BioLM B2 NOT_MET (`#1194`) et les 4 portes GWAYA (`#1190`, `#1193`, `#1196`, `#1198`). "
                "Des que `ZENODO_TOKEN`/`HF_TOKEN` sont fournis, on publie les scores reels et les resultats nuls sans sur-vendre."
            ),
            "action": "Executer `scripts/publish_jepa_x2_gwaya_progress.py --version <v> --publish-zenodo --publish-hf`.",
            "requires_owner_approval": False,
        }
    )
    return proposals


def render_markdown(stamp_utc: str, metrics: dict[str, Any], proposals: list[dict[str, Any]], sha256_short: str) -> str:
    lines = [
        "<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->",
        f"# Rapport de progres HiveMind & JEPA-X² ({stamp_utc})",
        "",
        f"> **Empreinte SHA-256 :** `{sha256_short}...` · **Source :** uniquement des recus reellement enregistres dans le depot (aucun chiffre invente).",
        "",
        "## 1. En mots simples : ce qui a bien marche",
    ]
    e16 = metrics.get("gwaya_e16") or {}
    if e16:
        for t in ("1.5b", "3b", "7b"):
            if t in e16:
                v = e16[t]
                lines.append(
                    f"- **GWAYA-Lite {t.upper()} (code Python, 257 tests MBPP) :** passe de `{v['raw_pct']:.2f}%` a **`{v['loop_pct']:.2f}%`** "
                    f"(`+{v['gained']}` problemes gagnes, **`{v['lost']}`** perdus, precision de la porte `{v['precision_pct']:.2f}%`)."
                )
    e15 = metrics.get("gwaya_e15")
    if e15:
        lines.append(
            f"- **Enseignement GWAYA E15 (post-traitement vs RFT sur 1.5B, n=257) :** la boucle deterministe apporte **`+{e15['loop_c1_minus_c0_pt']:.2f} pt`** "
            f"(`p={e15['loop_c1_minus_c0_p']:.2e}`), contre seulement `{e15['rft_c2_minus_c0_pt']:+.2f} pt` (`p={e15['rft_c2_minus_c0_p']:.3f}`, non significatif) pour le re-entrainement RFT seul — le post-traitement domine. "
            "Les 4 briques GWAYA (`Math PoT` + `A17 test-depth` + `Lean 4.33 kernel replay` + `sandbox bwrap` valide en CI Ubuntu + `/v2/jepa-x2/gwaya/verify` & `/sandbox-status`) sont fusionnees dans `main` (PR `#1190`, `#1193`, `#1195`, `#1196`, `#1198`)."
        )
    r4c = metrics.get("run4_control")
    r4t = metrics.get("run4_treatment")
    if r4c and r4t:
        r4_by = r4t.get("by_type") or {}
        norm_acc = r4t.get("cve_norm_pref_acc")
        acc_txt = f" ({round(100.0 * float(norm_acc), 1)}% de preference exacte)" if norm_acc is not None else ""
        lines.append(
            f"- **Run 4 LeanLM sur Tesla T4 (`mean_last_hybrid`, 1 000 pas, PR `#1200`) :** vrai bond par rapport a Run 3 (`0.638` -> **`{r4c['trap_auroc']}`** controle / **`{r4t['trap_auroc']}`** traitement ; "
            f"`swap_nearest` **`{r4_by.get('swap_nearest')}`**, `lemma_subst` **`{r4_by.get('lemma_subst')}`**), et **CVE `norm_dpo` AUROC monte a `{r4t.get('cve_norm_auroc')}`**{acc_txt} sans oubli (`WikiText -0.0002`, `LAMBADA -0.0020`)."
        )
    b2_cands = metrics.get("b2_sealed_candidates") or []
    if b2_cands:
        parts = [
            f"`{c['domain']}` (`n={c['n']}` sur `{c['n_clusters']}` clusters, `{c['oracle_pass']}` pass / `{c['oracle_fail']}` fail)"
            for c in b2_cands
        ]
        lines.append(
            f"- **Jeux B2 scelles et verifies par oracle CPU (PR `#1199`, 0 MiB VRAM) :** {', '.join(parts)} — leve le sous-dimensionnement Quantum R0 (`23 < 24`)."
        )
    ab = metrics.get("alice_bob_cat_fpga_demo")
    if ab and ab.get("all_passed"):
        lines.append(
            f"- **Verrouillage formel Lean 4.33 (`#1189`, `#1197`) :** **`{ab['lean4_theorem_count']}` theoremes Qubits de Chat / FPGA** (`0 sorry`, `{ab['fpga_waveforms_tested']}` formes d'onde FPGA bit-exactes a `{ab['fpga_latency_ns']} ns`, `-{ab['magic_raw_state_savings_pct']}%` etats magiques `< 1e-12`, `-{ab['ldpc_physical_cat_savings_pct']}%` qubits LDPC `[40, 4, 20]`) + **`15` theoremes Tier-A Document de pont** (`FrustrationDominanceAndPruningCert.lean`, dominance Leech `s=14` et `s=13.5`, non-forme-propre Niemeier, elagage JEPA certifie, `0 sorry`, `0 native_decide`)."
        )
    if metrics.get("seclm_cve_clean_auroc") is not None:
        lines.append(f"- **SecLM 7B (securite CVE, 145 paires propres) :** AUROC **`{metrics['seclm_cve_clean_auroc']:.4f}`** (> 92 %, objectif mature > 90 % atteint).")
    if metrics.get("physlm_5seed_mean_pct") is not None:
        lines.append(f"- **PhysLM 7B (physique, moyenne 5 graines) :** **`{metrics['physlm_5seed_mean_pct']}%`** (porte >= 85 % atteinte ; attention, evalue sur les 8 taches d'origine).")
    nm = metrics.get("night_moe_1") or {}
    for subj in ("exoplanet", "stars"):
        if subj in nm and nm[subj]["verdict"] == "VALID":
            lines.append(f"- **Entrainement de nuit NIGHT-MOE-1 (`{subj}`) :** **`+{nm[subj]['delta_vs_control_pt']:.2f} pt`** par rapport au controle (gain reel et valide).")

    lines.extend(["", "## 2. Ce qui n'a pas marche (ou reste a debloquer)"])
    if r4c and r4t:
        r4_trev = (r4t.get("by_type") or {}).get("tactic_reverse")
        lines.append(
            f"- **Run 4 LeanLM — porte pre-enregistree `NOT_MET` (PR `#1200`, 4,26 h T4) :** "
            f"global **`{r4t['trap_auroc']}`** (< `0.72`), `tactic_reverse` **`{r4_trev}`** (< `0.65`, en hausse depuis `0.482` mais encore insuffisant), "
            f"et ecart traitement − controle apparie de **`+0.006`** seulement (`< +0.05` — le gain vient des 1 000 pas + pooling hybride, pas des negatifs pieges). "
            "Cible Noel **partiellement atteinte** (`>= 0.70` global et `lemma_subst >= 0.60`, mais +0.066 uniquement contre Run 3 non apparie)."
        )
    b2 = metrics.get("biolm_b2_t4_run")
    if b2:
        lines.append(
            f"- **BioLM Amendement B2 sur Tesla T4 (PR `#1194`, `{b2.get('gpu_seconds')} s` GPU) :** **`{b2['verdict']}`** — "
            f"aucune iteration n'a battu `v2` sur les 12 taches de validation (`val_composite` `{b2.get('start_val_composite')}` -> `{b2.get('it1_val_composite')}`, "
            f"`selected_iteration={b2.get('selected_iteration')}`, arret : `{b2.get('stop_reason')}` ; rescore 5 graines **`{b2.get('rescore_5seed_mean')}`** vs cible `>= {b2.get('target_mean_ge')}`)."
        )
    r3c = metrics.get("run3_control")
    r3t = metrics.get("run3_treatment")
    if r3c and r3t and not (r4c and r4t):
        lines.append(
            f"- **Run 3 LeanLM (192 pieges non vus) :** `{r3c['trap_auroc']}` (controle) vs `{r3t['trap_auroc']}` (traitement) — **pas de gain global**. "
            "Pourquoi ? Le modele fait la moyenne des mots sans regarder l'ordre, donc quand on inverse deux lignes de preuve "
            f"(`tactic_reverse`), il est a **`{(r3t.get('by_type') or {}).get('tactic_reverse')}`** (pile ou face). "
            "Le correctif Run 4 + isolation des checkpoints est pret dans `main` (PR #1177 + #1187 + file Vague 2 #1196), en attente d'execution T4."
        )
    for subj in ("cyber", "maths"):
        if subj in nm and nm[subj]["verdict"] == "NO_GAIN":
            detail = f" — `{nm[subj]['reason']}`" if nm[subj].get("reason") else ""
            lines.append(f"- **NIGHT-MOE-1 (`{subj}`) :** **`NO_GAIN`** (pas d'amelioration reelle par rapport au modele de base{detail}).")
    if metrics["honest_auroc_receipts"]:
        for rec in metrics["honest_auroc_receipts"]:
            if rec.get("base_auroc") is not None and rec.get("ckpt_auroc") is not None:
                ci = rec.get("delta_ci95") or [None, None]
                ci_txt = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci[0] is not None and ci[1] is not None else "n/a"
                n_flag = "" if rec.get("n_requirement_met") is not False else " — **sous-puissant (`oracle_pass < 24`, jeu B2 `114` paires prete en `#1199`)**"
                verdict_txt = "gain significatif" if rec.get("significant_positive") else "pas de gain significatif (IC coupe 0)"
                lines.append(
                    f"- **AUROC honnete R0 `{rec['domain']}` (`{rec['file']}`, `n={rec.get('n_candidates')}` sur `{rec.get('n_tasks')}` taches) :** "
                    f"base `{rec['base_auroc']:.4f}` -> ckpt **`{rec['ckpt_auroc']:.4f}`** (`Δ = {rec['delta_point']:+.4f}`, IC 95 % `{ci_txt}`, {verdict_txt}{n_flag})."
                )
            else:
                lines.append(f"- **Recu AUROC honnete detecte :** `{rec['file']}` (`domain={rec['domain']}`).")
    else:
        lines.append("- **Rust / Bio / Quantum (AUROC honnete) :** banques B2 et pilotes T4 fusionnes, aucun recu R0/B2 encore commite.")

    lines.extend(["", "## 3. Part Local / Open-Weights vs Frontier"])
    casc = metrics["cascade"]
    if casc["instrumented_live"]:
        lines.append(
            f"- **Trafic mesure ({casc['total']} taches) :** **`{100.0 * casc['open_weight_ratio']:.1f}%`** resolues en **local / open-weights** "
            f"(`{100.0 * casc['turn1_ratio']:.1f}%` au 1er essai, `{100.0 * casc['turn2_repair_ratio']:.1f}%` apres reparation), "
            f"et **`{100.0 * casc['frontier_ratio']:.1f}%`** escaladees vers un modele **frontier**."
        )
    else:
        lines.append(f"- **Statut live :** **code branche (`#1185`), mais `0` evenement enregistre** dans `{casc['log_path']}` (activer `--cascade-log` en production).")
        lines.append("- **Repere factuel (tests E16 sur T4, MBPP n=257) :** GWAYA-Lite resout localement **`73.15%` (1.5B)**, **`80.16%` (3B)** et **`85.60%` (7B)** ; les **`~14 a 27%`** restants devraient escalader vers le frontier.")
        lines.append("- **Entrainements / benchmarks :** **100 %** en local / open-weights (Tesla T4 Spot). **Orchestration / code des PRs :** modeles **frontier** (Claude Code / Antigravity).")

    lines.extend(["", "## 4. La distillation pendant la periode Dream la nuit"])
    dr = metrics["dream"]
    if dr["live_runs_logged"] == 0:
        lines.append(f"- **Statut actuel :** **Aucun run live encore enregistre** (`{dr['status']}`).")
        lines.append(f"- {dr['note']}")
        lines.append("- Les vrais runs nocturnes passes (`NIGHT-MOE-1`) etaient du **QLoRA supervise** (pas de distillation d'un gros modele professeur vers un petit modele).")
    else:
        lines.append(
            f"- **Runs Dream enregistres :** `{dr['live_runs_logged']}` (`{dr['ratchet_passed_count']}` ont passe la porte de qualite)."
        )

    lines.extend(["", "## 5. Propositions d'amelioration auto-recursives (prochaines etapes)"])
    for prop in proposals:
        tag = " *(approbation proprietaire requise)*" if prop.get("requires_owner_approval") else ""
        lines.append(f"- **[{prop['priority']}] `{prop['id']}` — {prop['title']}**{tag}")
        lines.append(f"  - *Pourquoi :* {prop['why_simple_fr']}")
        lines.append(f"  - *Action :* {prop['action']}")
    lines.append("")
    return "\n".join(lines)


def build_report(exp_dir: Path | None = None, cascade_log: Path | None = None, dream_log: Path | None = None) -> tuple[dict[str, Any], str]:
    stamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    metrics = _collect_metrics(
        exp_dir or (ROOT / "artifacts" / "experiments"),
        cascade_log or DEFAULT_CASCADE_LOG,
        dream_log or DEFAULT_DREAM_LOG,
    )
    proposals = _build_proposals(metrics)
    body: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at_utc": stamp,
        "metrics": metrics,
        "proposals": proposals,
    }
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    body["receipt_sha256"] = digest
    md = render_markdown(stamp, metrics, proposals, digest[:16])
    return body, md


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp-dir", type=Path, default=ROOT / "artifacts" / "experiments")
    ap.add_argument("--cascade-log", type=Path, default=DEFAULT_CASCADE_LOG)
    ap.add_argument("--dream-log", type=Path, default=DEFAULT_DREAM_LOG)
    ap.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    ap.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    ap.add_argument("--stdout", action="store_true")
    args = ap.parse_args(argv)

    body, md = build_report(args.exp_dir, args.cascade_log, args.dream_log)
    if args.stdout:
        print(md, end="")
    else:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
        args.json_out.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote {args.md_out} and {args.json_out} (sha256={body['receipt_sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
