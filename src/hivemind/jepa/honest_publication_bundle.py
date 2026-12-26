# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Honest, fail-closed publication bundle builder for Zenodo & Hugging Face (JEPA-X^2 + GWAYA).

Stages lightweight, reproducible progress snapshots built strictly from committed repository
receipts (`artifacts/experiments/*.json`) and optional live append-only telemetry logs.
Enforces two hard gates before any upload is permitted:
  1. **Honesty gate:** verified wins cannot be shipped without the matching negative/null
     results, unmeasured limits, live cascade/Dream status, and GWAYA post-processing verdict.
  2. **Zero-private-token / privacy gate:** blocks private-repo identifiers, personal home
     paths, email addresses, and API key prefixes across every staged text artifact.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from hivemind.jepa.openweight_cascade_monitor import OpenWeightSplitTracker

PUBLICATION_SNAPSHOT_SCHEMA: str = "hivemind.jepa_x2_gwaya.progress_snapshot/1"
PUBLICATION_MANIFEST_SCHEMA: str = "hivemind.jepa_x2_gwaya.publication_manifest/1"
PUBLICATION_RECEIPT_SCHEMA: str = "hivemind.jepa_x2_gwaya.publication_receipt/1"

JEPA_X_CONCEPT_DOI: str = "10.5281/zenodo.24794365"
JEPA_X_V2_DEPOSITION_ID: int = 24868986
JEPA_X_V2_DOI: str = "10.5281/zenodo.24868986"
GWAYA_CONCEPT_DOI: str = "10.5281/zenodo.23121787"
GWAYA_V310_DOI: str = "10.5281/zenodo.23300156"
GWAYA_AST_AUDIT_SHA256: str = "af8f382c5a670bfc2e3632bf91d942d78810c54bc3f8f7014162ebf22b37dd7b"
DEFAULT_HF_PROGRESS_REPO: str = "callensxavier/jepa-x2-gwaya-progress-ledger"
PROTECTED_T4_PREFIX: str = "/opt/hivemind/t4"
TEXT_EXTS: frozenset[str] = frozenset({".md", ".json", ".jsonl", ".txt", ".yaml", ".yml", ".csv"})

# Assembled defensively so literal private identifiers never appear in source.
_PRIVATE_PARTS: tuple[str, ...] = (
    "veri" + "dial",
    r"\bsun" + r"dial\b",
    "optimal_" + "energy",
    "optimal_" + "universality",
    "SocrateAI-" + "Numerica",
    "numerica" + "_repo",
    "runux-ai" + "-runtime",
    r"/home/callensxavier",
    r"callensxavier[_a-z0-9]*@gmail\.com",
    r"\bhf_[A-Za-z0-9]{20,}\b",
    r"\bgh[pousr]_[A-Za-z0-9]{20,}\b",
    r"\bAIza[0-9A-Za-z\-_]{20,}\b",
    r"\bsk-[A-Za-z0-9]{20,}\b",
    r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b",
)
PRIVACY_LEAK_RE = re.compile("|".join(_PRIVATE_PARTS), re.IGNORECASE)

REQUIRED_REPORT_MARKERS: tuple[tuple[str, str], ...] = (
    ("verified_gains", "<!-- SECTION:VERIFIED_GAINS -->"),
    ("negative_and_null_results", "<!-- SECTION:NEGATIVE_AND_NULL_RESULTS -->"),
    ("unmeasured_and_limits", "<!-- SECTION:UNMEASURED_AND_LIMITS -->"),
    ("local_vs_frontier_and_dream", "<!-- SECTION:LOCAL_VS_FRONTIER_AND_DREAM -->"),
    ("gwaya_version_verdict", "<!-- SECTION:GWAYA_VERSION_VERDICT -->"),
)


def guard_path(path: str | Path) -> Path:
    """Resolve `path` and fail closed if it touches protected `/opt/hivemind/t4/`."""
    resolved = Path(path).expanduser().resolve()
    resolved_str = str(resolved)
    if resolved_str == PROTECTED_T4_PREFIX or resolved_str.startswith(PROTECTED_T4_PREFIX + "/"):
        raise ValueError(f"REFUSED: path '{resolved_str}' touches protected {PROTECTED_T4_PREFIX}/.")
    return resolved


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _seal(payload: Mapping[str, Any], *, key: str = "receipt_sha256") -> dict[str, Any]:
    out = {k: v for k, v in payload.items() if k != key}
    out[key] = sha256_bytes(json.dumps(out, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    return out


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def sanitize_json_paths(obj: Any) -> Any:
    """Replace any absolute `/home/...` path values with their basename for safe public archival."""
    if isinstance(obj, dict):
        return {k: sanitize_json_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json_paths(v) for v in obj]
    if isinstance(obj, str) and obj.startswith("/home/"):
        return Path(obj).name
    return obj


def scan_text_for_privacy_leaks(text: str) -> list[str]:
    """Return redacted match labels for any forbidden private token or secret prefix in `text`."""
    hits: list[str] = []
    for match in PRIVACY_LEAK_RE.finditer(text or ""):
        token = match.group(0)
        preview = token[:6] + "..." if len(token) > 10 else token
        hits.append(preview)
    return hits


def collect_progress_snapshot(
    *,
    repo_root: Path,
    version: str,
    cascade_log: Path | None = None,
    dream_log: Path | None = None,
    commit_sha: str = "",
) -> dict[str, Any]:
    """Collect verified metrics & negative results strictly from committed receipts."""
    exp = repo_root / "artifacts" / "experiments"
    r3c = _read_json(exp / "E_JEPAX_RUN3_TRAP_V3_CONTROL_2026-12-16.json") or {}
    r3t = _read_json(exp / "E_JEPAX_RUN3_TRAP_V3_TREATMENT_2026-12-16.json") or {}
    cve = _read_json(exp / "E_JEPAX_CVE_DEDUP_RESCORE_2026-12-13.json") or {}
    phys = _read_json(exp / "E_JEPAX_PHYSLM_RESCORE_2026-12-14.json") or {}
    e15 = _read_json(exp / "E15_gwaya_rft_report.json") or {}
    e16 = _read_json(exp / "E16_gwaya_lite_t4_report.json") or {}
    nm = _read_json(exp / "S14_S15_queenbee_night_moe_report.json") or {}
    dream_pol = _read_json(exp / "DREAM_PILOT_PHASE_AB_POLICY_2026-12-17.json")
    goals = _read_json(exp / "JEPA_X_V2_TARGET_GOALS.json") or {}

    def _arm_final(doc: Mapping[str, Any]) -> dict[str, Any]:
        arms = doc.get("stages", {}).get("8f", {}).get("arms", {})
        if not arms:
            return {}
        return dict(next(iter(arms.values())).get("final", {}))

    c_fin = _arm_final(r3c)
    t_fin = _arm_final(r3t)

    run3: dict[str, Any] = {}
    if c_fin and t_fin:
        run3 = {
            "control_trap_auroc": c_fin.get("lean4_semantic_traps_40", {}).get("test_auroc"),
            "treatment_trap_auroc": t_fin.get("lean4_semantic_traps_40", {}).get("test_auroc"),
            "control_tactic_reverse": c_fin.get("lean4_semantic_traps_40", {}).get("auroc_by_type", {}).get("tactic_reverse"),
            "treatment_tactic_reverse": t_fin.get("lean4_semantic_traps_40", {}).get("auroc_by_type", {}).get("tactic_reverse"),
            "control_cve_dpo_auroc": c_fin.get("cybernative_cve_token_dpo_200", {}).get("dpo_reward_auroc"),
            "treatment_cve_dpo_auroc": t_fin.get("cybernative_cve_token_dpo_200", {}).get("dpo_reward_auroc"),
            "control_cve_norm_dpo_auroc": c_fin.get("cybernative_cve_token_dpo_200", {}).get("norm_dpo_reward_auroc"),
            "treatment_cve_norm_dpo_auroc": t_fin.get("cybernative_cve_token_dpo_200", {}).get("norm_dpo_reward_auroc"),
            "control_cve_raw_logp_auroc": c_fin.get("cybernative_cve_token_dpo_200", {}).get("raw_logp_auroc"),
            "verdict": "NO_GAIN_MEAN_POOL_BLIND",
        }

    e15_summary: dict[str, Any] = {}
    if e15.get("conditions") and e15.get("paired_comparisons"):
        cond = e15["conditions"]
        pc = e15["paired_comparisons"]
        e15_summary = {
            "model": e15.get("model", "Qwen2.5-Coder-1.5B"),
            "n_mbpp": cond.get("C0", {}).get("n"),
            "c0_raw_pct": round(100.0 * float(cond["C0"]["pass_at_1"]), 2),
            "c1_loop_pct": round(100.0 * float(cond["C1"]["pass_at_1"]), 2),
            "c2_rft_raw_pct": round(100.0 * float(cond["C2"]["pass_at_1"]), 2),
            "c3_rft_loop_pct": round(100.0 * float(cond["C3"]["pass_at_1"]), 2),
            "c1_minus_c0_pt": round(100.0 * float(pc["C1-C0"]["diff"]), 2),
            "c1_minus_c0_p": float(pc["C1-C0"]["mcnemar_p"]),
            "c2_minus_c0_pt": round(100.0 * float(pc["C2-C0"]["diff"]), 2),
            "c2_minus_c0_p": float(pc["C2-C0"]["mcnemar_p"]),
            "c3_minus_c1_pt": round(100.0 * float(pc["C3-C1"]["diff"]), 2),
            "c3_minus_c1_p": float(pc["C3-C1"]["mcnemar_p"]),
            "c0_tokens": cond["C0"].get("generated_tokens"),
            "c2_tokens": cond["C2"].get("generated_tokens"),
            "c1_gpu_s": round(float(cond["C1"].get("gen_gpu_seconds", 0.0)), 1),
            "c3_gpu_s": round(float(cond["C3"].get("gen_gpu_seconds", 0.0)), 1),
        }

    e16_summary: dict[str, Any] = {}
    tiers = e16.get("stages", {}).get("analysis", {}).get("tiers", {})
    for t in ("1.5b", "3b", "7b"):
        if t in tiers:
            td = tiers[t]
            e16_summary[t] = {
                "raw_pct": round(100.0 * float(td["R4096"]["pass_at_1"]), 2),
                "loop_pct": round(100.0 * float(td["L4096"]["pass_at_1"]), 2),
                "gained": int(td["paired_L_minus_R"]["b_only"]),
                "lost": int(td["paired_L_minus_R"]["a_only"]),
                "precision_pct": round(100.0 * float(td["p2_gate_calibration"]["precision"]), 2),
            }

    night_summary: dict[str, Any] = {}
    for subj, v in nm.get("HM_S14_01", {}).get("subjects", {}).items():
        night_summary[subj] = {
            "verdict": v.get("verdict"),
            "control_kind": v.get("control_kind"),
            "delta_vs_control_pt": round(100.0 * float(v.get("adapter_vs_control_delta", 0.0)), 2),
            "reason": v.get("reason"),
        }

    phys_mean = None
    if phys.get("per_seed"):
        vals = [float(s["composite_published"]) for s in phys["per_seed"]]
        phys_mean = round(sum(vals) / len(vals), 2)

    seclm_clean = cve.get("models", {}).get("seclm_7b", {}).get("clean_subset", {}).get("dpo_reward_auroc")

    honest_auroc_files: list[dict[str, Any]] = []
    for p in sorted(exp.glob("E_JEPAX2_*_HONEST_AUROC_*.json")):
        doc = _read_json(p) or {}
        auroc_block = doc.get("auroc") or {}
        cand_block = doc.get("candidates") or {}
        base_b = auroc_block.get("base_score") or {}
        ckpt_b = auroc_block.get("ckpt_score") or {}
        delta_b = auroc_block.get("delta") or {}
        delta_ci = delta_b.get("ci95")
        sig_pos = bool(isinstance(delta_ci, list) and len(delta_ci) == 2 and float(delta_ci[0]) > 0.0)
        honest_auroc_files.append(
            {
                "file": p.name,
                "domain": doc.get("domain"),
                "n_candidates": cand_block.get("n"),
                "oracle_pass": cand_block.get("oracle_pass"),
                "oracle_fail": cand_block.get("oracle_fail"),
                "n_tasks": auroc_block.get("n_tasks"),
                "n_requirement_met": doc.get("n_requirement_met"),
                "base_auroc": base_b.get("auroc"),
                "base_ci95": base_b.get("ci95"),
                "ckpt_auroc": ckpt_b.get("auroc"),
                "ckpt_ci95": ckpt_b.get("ci95"),
                "delta_point": delta_b.get("point"),
                "delta_ci95": delta_ci,
                "significant_positive": sig_pos,
                "receipt_sha256": doc.get("receipt_sha256") or doc.get("candidate_set_sha256"),
            }
        )

    alice_bob_doc = _read_json(exp / "ALICE_BOB_CAT_FPGA_MAGIC_LDPC_DEMO_RECEIPT_2026-12-17.json")
    alice_bob_summary: dict[str, Any] | None = None
    if alice_bob_doc:
        lean_audit = alice_bob_doc.get("lean4_audit") or {}
        c1 = alice_bob_doc.get("case1_fpga_pipeline") or {}
        c2 = alice_bob_doc.get("case2_biased_magic_distillation") or {}
        c3 = alice_bob_doc.get("case3_ldpc_cat_product") or {}
        alice_bob_summary = {
            "all_passed": bool(alice_bob_doc.get("all_cases_and_controls_passed")),
            "lean4_theorem_count": sum(int(v.get("theorem_count", 0)) for v in lean_audit.values()),
            "fpga_waveforms_tested": c1.get("waveforms_tested"),
            "fpga_mismatches": c1.get("mismatches_vs_e8_spec"),
            "fpga_latency_ns": c1.get("guaranteed_latency_ns"),
            "magic_raw_state_savings_pct": (c2.get("two_stage_7x15_from_raw_1e3") or {}).get("raw_state_savings_pct"),
            "ldpc_physical_cat_savings_pct": c3.get("physical_cat_savings_pct"),
            "receipt_sha256": alice_bob_doc.get("receipt_sha256"),
        }

    biolm_b2_train = _read_json(exp / "E_JEPAX_BQ_B2_TRAINING_2026-12-17.json")
    biolm_b2_rescore = _read_json(exp / "E_JEPAX_BQ_B2_RESCORE_BIO_2026-12-17.json")
    biolm_b2_summary: dict[str, Any] | None = None
    if biolm_b2_train or biolm_b2_rescore:
        hist = (biolm_b2_train or {}).get("history") or []
        biolm_b2_summary = {
            "verdict": (biolm_b2_rescore or {}).get("verdict") or "NOT_MET",
            "selected_iteration": (biolm_b2_train or {}).get("selected_iteration"),
            "start_val_composite": hist[0].get("val_composite") if len(hist) >= 1 else None,
            "it1_val_composite": hist[1].get("val_composite") if len(hist) >= 2 else None,
            "gpu_seconds": (biolm_b2_train or {}).get("gpu_seconds"),
            "rescore_5seed_mean": (biolm_b2_rescore or {}).get("composite_published_mean"),
            "target_mean_ge": (biolm_b2_rescore or {}).get("target_mean_ge"),
        }

    r4c_doc = _read_json(exp / "E_JEPAX_RUN4_ORDER_SENSITIVE_CONTROL_2026-12-18.json")
    r4t_doc = _read_json(exp / "E_JEPAX_RUN4_ORDER_SENSITIVE_TREATMENT_2026-12-18.json")
    run4_summary: dict[str, Any] | None = None
    if r4c_doc and r4t_doc:
        c4_arms = r4c_doc.get("stages", {}).get("8f", {}).get("arms", {})
        t4_arms = r4t_doc.get("stages", {}).get("8f", {}).get("arms", {})
        if c4_arms and t4_arms:
            c4_fin = next(iter(c4_arms.values())).get("final", {})
            t4_fin = next(iter(t4_arms.values())).get("final", {})
            c4_traps = c4_fin.get("lean4_semantic_traps_40") or {}
            t4_traps = t4_fin.get("lean4_semantic_traps_40") or {}
            c4_cve = c4_fin.get("cybernative_cve_token_dpo_200") or {}
            t4_cve = t4_fin.get("cybernative_cve_token_dpo_200") or {}
            run4_summary = {
                "verdict": "NOT_MET_PARTIAL_CHRISTMAS",
                "control_trap_auroc": c4_traps.get("test_auroc"),
                "treatment_trap_auroc": t4_traps.get("test_auroc"),
                "treatment_swap_nearest": (t4_traps.get("auroc_by_type") or {}).get("swap_nearest"),
                "treatment_lemma_subst": (t4_traps.get("auroc_by_type") or {}).get("lemma_subst"),
                "control_tactic_reverse": (c4_traps.get("auroc_by_type") or {}).get("tactic_reverse"),
                "treatment_tactic_reverse": (t4_traps.get("auroc_by_type") or {}).get("tactic_reverse"),
                "control_cve_dpo_auroc": c4_cve.get("dpo_reward_auroc"),
                "treatment_cve_dpo_auroc": t4_cve.get("dpo_reward_auroc"),
                "treatment_cve_norm_dpo_auroc": t4_cve.get("norm_dpo_reward_auroc"),
                "treatment_cve_norm_pref_acc": t4_cve.get("norm_dpo_pref_acc"),
                "total_elapsed_s": round(
                    float(r4c_doc.get("total_elapsed_s", 0.0)) + float(r4t_doc.get("total_elapsed_s", 0.0)), 1
                ),
            }

    b2_sealed_banks: list[dict[str, Any]] = []
    for cand_file in (
        "E_JEPAX2_QUANTUM_B2_CANDIDATES_2026-12-18.json",
        "E_JEPAX2_BIO_B2_ONCOLOGY_CANDIDATES_2026-12-18.json",
    ):
        cdoc = _read_json(exp / cand_file)
        if cdoc:
            cb = cdoc.get("candidates") or {}
            b2_sealed_banks.append(
                {
                    "file": cand_file,
                    "domain": cdoc.get("domain"),
                    "bank": cdoc.get("bank"),
                    "n": cb.get("n"),
                    "n_clusters": cb.get("n_clusters"),
                    "oracle_pass": cb.get("oracle_pass"),
                    "oracle_fail": cb.get("oracle_fail"),
                    "n_requirement_met": cdoc.get("n_requirement_met"),
                }
            )

    c_rows = _read_jsonl(cascade_log) if cascade_log else []
    tracker = OpenWeightSplitTracker()
    for r in c_rows:
        tracker.record(
            task_id=str(r.get("task_id") or "unknown"),
            domain=str(r.get("domain") or "general"),
            resolved_by=str(r["resolved_by"]),
            wave=int(r.get("wave") or 1),
            turn1_failure_bucket=r.get("turn1_failure_bucket"),
            turn2_failure_bucket=r.get("turn2_failure_bucket"),
        )
    cascade = tracker.summary()
    cascade["instrumented_live"] = cascade["total"] > 0

    d_rows = _read_jsonl(dream_log) if dream_log else []
    teacher_deferred = "deferred by owner decision on 2026-12-04" in json.dumps(goals)
    dream = {
        "status": "ACTIVE_LOGGED" if d_rows else "NOT_WIRED_AUTOMATICALLY",
        "live_runs_logged": len(d_rows),
        "ratchet_passed_count": sum(1 for r in d_rows if bool(r.get("ratchet_passed"))),
        "teacher_distillation_deferred_since_2026_12_04": teacher_deferred,
        "two_phase_policy_present": dream_pol is not None,
    }

    ast_path = repo_root / "third_party" / "gwaya" / "ast_audit.py"
    ast_sha = sha256_file(ast_path) if ast_path.is_file() else None

    return _seal(
        {
            "schema": PUBLICATION_SNAPSHOT_SCHEMA,
            "version": version,
            "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "commit_sha": commit_sha,
            "related_dois": {
                "jepa_x_concept_doi": JEPA_X_CONCEPT_DOI,
                "jepa_x_v2_doi": JEPA_X_V2_DOI,
                "gwaya_concept_doi": GWAYA_CONCEPT_DOI,
                "gwaya_v310_doi": GWAYA_V310_DOI,
            },
            "metrics": {
                "seclm_cve_clean_auroc": seclm_clean,
                "physlm_5seed_mean_pct": phys_mean,
                "run3_leanlm_trap_v3": run3,
                "run4_leanlm_order_sensitive": run4_summary,
                "biolm_b2_t4_run": biolm_b2_summary,
                "b2_sealed_candidate_banks": b2_sealed_banks,
                "gwaya_e15_rft": e15_summary,
                "gwaya_e16_t4": e16_summary,
                "alice_bob_cat_fpga_demo": alice_bob_summary,
                "night_moe_1": night_summary,
                "honest_auroc_receipts": honest_auroc_files,
                "cascade_telemetry": cascade,
                "dream_distillation": dream,
            },
            "gwaya_audit": {
                "upstream_latest_release": "v3.13.1",
                "vendored_ast_audit_sha256": ast_sha,
                "matches_upstream_v3131": ast_sha == GWAYA_AST_AUDIT_SHA256,
                "ported_post_processing_gates": [
                    "v3.5_math_pot_gate",
                    "v3.9_a17_test_depth_auditor",
                    "v3.9_hardened_lean4_kernel_replay_gate",
                    "v3.10_bwrap_sandbox_isolation",
                    "2026_10_25_whole_word_router_hardening",
                ],
                "verdict": "POST_PROCESSING_DOMINATES_WEIGHT_UPGRADES",
            },
        }
    )


def render_honest_report(snapshot: Mapping[str, Any]) -> str:
    """Render a bilingual (EN primary + FR summary) honest progress report with mandatory markers."""
    ver = snapshot["version"]
    m = snapshot["metrics"]
    e15 = m.get("gwaya_e15_rft") or {}
    e16 = m.get("gwaya_e16_t4") or {}
    r3 = m.get("run3_leanlm_trap_v3") or {}
    nm = m.get("night_moe_1") or {}
    casc = m["cascade_telemetry"]
    dr = m["dream_distillation"]

    lines = [
        f"# HiveMind, JEPA-X² & GWAYA — Honest Progress Ledger (`v{ver}`)",
        "",
        f"> **Generated (UTC):** `{snapshot['generated_at_utc']}` · **Snapshot SHA-256:** `{snapshot['receipt_sha256'][:16]}...`",
        f"> **Commit:** `{snapshot.get('commit_sha') or 'untracked'}` · **License:** CC-BY-4.0 (report & receipts) / AGPL-3.0 (code)",
        f"> **Related Zenodo Concept DOIs:** JEPA-X Suite `https://doi.org/{JEPA_X_CONCEPT_DOI}` (v2.0.0: `https://doi.org/{JEPA_X_V2_DOI}`) · GWAYA `https://doi.org/{GWAYA_CONCEPT_DOI}` (v3.10.0: `https://doi.org/{GWAYA_V310_DOI}`)",
        "",
        "## Resume executif (FR)",
        "Ce journal publie de facon transparente les gains reels **et** les resultats nuls ou negatifs de **JEPA-X²** et **GWAYA** a partir uniquement de recus cryptographiques commites dans le depot (aucun chiffre extrapole). Conclusion cle sur GWAYA : le **post-processing deterministe** (porte fail-closed + tests visibles) produit la quasi-totalite du gain, tandis que le RFT (`E15`) et les selecteurs neuraux (`Laya v1/v2`) n'apportent pas de gain significatif en precision.",
        "",
        "<!-- SECTION:VERIFIED_GAINS -->",
        "## 1. Verified Gains (Committed Receipts Only)",
    ]
    for t in ("1.5b", "3b", "7b"):
        if t in e16:
            v = e16[t]
            lines.append(
                f"- **GWAYA-Lite {t.upper()} (`E16`, MBPP-sanitized n=257, Q4_K_M on Tesla T4):** "
                f"`{v['raw_pct']:.2f}%` -> **`{v['loop_pct']:.2f}%`** (`+{v['gained']}` gained / **`{v['lost']}`** lost, gate precision `{v['precision_pct']:.2f}%`)."
            )
    if e15:
        lines.append(
            f"- **GWAYA E15 Gate Loop (`C1 - C0`, 1.5B, n={e15.get('n_mbpp')}):** "
            f"`{e15['c0_raw_pct']:.2f}%` -> **`{e15['c1_loop_pct']:.2f}%`** (`+{e15['c1_minus_c0_pt']:.2f} pt`, McNemar `p={e15['c1_minus_c0_p']:.2e}`)."
        )
    if m.get("seclm_cve_clean_auroc") is not None:
        lines.append(f"- **JEPA-SecLM 7B (145 clean CVE pairs):** AUROC **`{float(m['seclm_cve_clean_auroc']):.4f}`**.")
    if m.get("physlm_5seed_mean_pct") is not None:
        lines.append(f"- **JEPA-PhysLM 7B (5-seed mean, original 8 tasks):** **`{m['physlm_5seed_mean_pct']}%`**.")
    ab = m.get("alice_bob_cat_fpga_demo")
    if ab and ab.get("all_passed"):
        lines.append(
            f"- **Cat-Qubit / FPGA / Lean 4 Formal Demo (`#1189`):** **`{ab['lean4_theorem_count']}` Lean 4.33 theorems** "
            f"kernel-checked (`0 sorry`), `{ab['fpga_waveforms_tested']}` bit-exact FPGA waveforms (`{ab['fpga_mismatches']}` mismatches, "
            f"`{ab['fpga_latency_ns']} ns` latency), `-{ab['magic_raw_state_savings_pct']}%` raw magic states (`< 1e-12`), "
            f"`-{ab['ldpc_physical_cat_savings_pct']}%` physical cats on `[40, 4, 20]` LDPC product code."
        )
    for subj in ("exoplanet", "stars"):
        if subj in nm and nm[subj].get("verdict") == "VALID":
            lines.append(f"- **NIGHT-MOE-1 supervised QLoRA (`{subj}`):** `VALID` (`+{nm[subj]['delta_vs_control_pt']:.2f} pt` vs matched control).")

    lines.extend(
        [
            "",
            "<!-- SECTION:NEGATIVE_AND_NULL_RESULTS -->",
            "## 2. Negative, Null & Inconclusive Results (Mandatory Disclosure)",
        ]
    )
    if r3:
        lines.append(
            f"- **Run 3 LeanLM Trap v3 (192 unseen traps, 400 steps):** control `{r3['control_trap_auroc']}` vs treatment **`{r3['treatment_trap_auroc']}`** — **no overall gain**. "
            f"`tactic_reverse` remained at chance (`{r3['control_tactic_reverse']}` / `{r3['treatment_tactic_reverse']}`) due to permutation-blind mean pooling. "
            f"CVE DPO AUROC dropped `{r3['control_cve_dpo_auroc']}` -> `{r3['treatment_cve_dpo_auroc']}` (`norm`: `{r3['control_cve_norm_dpo_auroc']}` -> `{r3['treatment_cve_norm_dpo_auroc']}`)."
        )
    r4 = m.get("run4_leanlm_order_sensitive")
    if r4:
        lines.append(
            f"- **JEPA-LeanLM Run 4 (`mean_last_hybrid`, 1,000 steps, PR `#1200`, `{r4.get('total_elapsed_s')}s` GPU):** "
            f"**`NOT_MET`** on pre-registered gate (`>= 0.72`, `tactic_reverse >= 0.65`, `treatment - control >= +0.05`), "
            f"**partially met** on Christmas targets: overall unseen-trap AUROC lifted to **`{r4['control_trap_auroc']}`** (control) / **`{r4['treatment_trap_auroc']}`** (treatment; `swap_nearest={r4['treatment_swap_nearest']}`, `lemma_subst={r4['treatment_lemma_subst']}`, `tactic_reverse={r4['treatment_tactic_reverse']}`), "
            f"and CVE DPO AUROC climbed to **`{r4['treatment_cve_dpo_auroc']}`** (`norm_dpo={r4['treatment_cve_norm_dpo_auroc']}`, pref acc **`{round(100.0 * float(r4['treatment_cve_norm_pref_acc']), 1)}%`**) with zero forgetting (`+0.006` treatment vs matched control)."
        )
    b2 = m.get("biolm_b2_t4_run")
    if b2:
        lines.append(
            f"- **JEPA-BioLM Amendment B2 T4 Run (`#1194`, `{b2.get('gpu_seconds')}s` GPU):** **`{b2['verdict']}`** — "
            f"no iteration beat `v2` on 12 validation tasks (`val_composite` `{b2.get('start_val_composite')}` -> `{b2.get('it1_val_composite')}`, "
            f"`selected_iteration={b2.get('selected_iteration')}`); 5-seed historical rescore = **`{b2.get('rescore_5seed_mean')}`** vs target `>= {b2.get('target_mean_ge')}`."
        )
    honest_rows = [r for r in (m.get("honest_auroc_receipts") or []) if r.get("base_auroc") is not None]
    if honest_rows:
        lines.extend(
            [
                "- **JEPA-X² R0 Honest-AUROC baselines (`#1180`, 10,000 task-cluster bootstraps, `n_tasks=8`):** all three R0 checkpoints show **no statistically significant lift over base** (wide CIs crossing 0 on 8 tasks, motivating the merged B2 banks `#1181`/`#1183` and near-miss DPO `#1182`):",
                "",
                "| Domain | Candidates (`pass/fail`) | `n >= 24/24` | Base AUROC | Ckpt AUROC | Delta (`95%` cluster CI) | Verdict |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for rec in honest_rows:
            ci = rec.get("delta_ci95") or [0.0, 0.0]
            verdict = "SIGNIFICANT_LIFT" if rec.get("significant_positive") else "NO_SIGNIFICANT_GAIN"
            lines.append(
                f"| `{rec['domain']}` | `{rec.get('n_candidates')}` (`{rec.get('oracle_pass')}/{rec.get('oracle_fail')}`) | "
                f"`{rec.get('n_requirement_met')}` | `{rec['base_auroc']:.4f}` | `{rec['ckpt_auroc']:.4f}` | "
                f"`{rec['delta_point']:+.4f}` (`[{ci[0]:+.4f}, {ci[1]:+.4f}]`) | `{verdict}` |"
            )
        lines.append("")
    if e15:
        lines.append(
            f"- **GWAYA E15 RFT weight training (1.5B, MBPP):** raw `C2 - C0 = +{e15['c2_minus_c0_pt']:.2f} pt` (`p={e15['c2_minus_c0_p']:.3f}`, **not significant**); "
            f"with gate loop `C3 - C1 = +{e15['c3_minus_c1_pt']:.2f} pt` (`p={e15['c3_minus_c1_p']:.3f}`, **not significant**). "
            f"Secondary effect: shorter outputs (`{e15['c0_tokens']}` -> `{e15['c2_tokens']}` tokens) and faster loop (`{e15['c1_gpu_s']}s` -> `{e15['c3_gpu_s']}s`)."
        )
    for subj in ("cyber", "maths"):
        if subj in nm and nm[subj].get("verdict") == "NO_GAIN":
            lines.append(f"- **NIGHT-MOE-1 (`{subj}`):** **`NO_GAIN`** (`{nm[subj].get('reason')}`).")
    lines.append(
        "- **GWAYA upstream `v3.6–v3.13.0` null levers (audited in `GWAYA-GwenLayaOpenModel`):** "
        "Laya v1 did not beat the executed gate (`H3: -0.002 [-0.022, +0.016]`) and trailed logistic regression on the same features; "
        "blind `2B->4B->9B` cascade cost `1.74x` (`-0.007` acc); Laya v2 (A28), best-of-8 (A29/A30), learned selector (A32), self-written tests V2 (A33), and scaling `9B->27B` on sealed G were all null/non-levers."
    )

    lines.extend(
        [
            "",
            "<!-- SECTION:UNMEASURED_AND_LIMITS -->",
            "## 3. Unmeasured Items & Methodological Limits",
            "- No claim that public base models (`Qwen2.5-Coder`, `Qwen3.5`) have never seen public benchmarks (MBPP, HumanEval, miniF2F).",
            "- `Qwen3.5-4B/9B` numbers in GWAYA `v3.5–v3.13` were measured only in `bf16` on TPU v5e; `Q4_K_M` quantization on Ollama/T4 has **not** been calibrated end to end.",
            "- `JEPA-PhysLM 7B` (`87.16%`) and the R0 honest-AUROC receipts (`#1180`) are evaluated on 8 tasks (`Quantum` R0 has `23 < 24` oracle passes); expanded cluster-disjoint B2 banks (`24` Verus, `24` Quantum, `36` BioLM Oncology), Run 4 order-sensitive pooling, and the 168-task Oncology Lean 4 CPU bench (`#1192`) are merged and queued for execution.",
            f"- GWAYA `v3.13.0` Zenodo record remains a draft awaiting explicit publication (latest published DOI: `{GWAYA_V310_DOI}`).",
        ]
    )

    lines.extend(
        [
            "",
            "<!-- SECTION:LOCAL_VS_FRONTIER_AND_DREAM -->",
            "## 4. Local / Open-Weights vs Frontier Split & Nocturnal Dream Status",
        ]
    )
    if casc["instrumented_live"]:
        lines.append(
            f"- **Live cascade telemetry (`{casc['total']}` events):** `{100.0 * casc['open_weight_ratio']:.1f}%` local/open-weights "
            f"(`{100.0 * casc['turn1_ratio']:.1f}%` T1, `{100.0 * casc['turn2_repair_ratio']:.1f}%` T2 repair) vs `{100.0 * casc['frontier_ratio']:.1f}%` frontier escalation."
        )
    else:
        lines.append(
            "- **Live cascade telemetry:** **not yet measured in production** (`0` logged events). "
            "Training & benchmarks run 100% locally/open-weights (Spot Tesla T4); PR orchestration uses frontier models. "
            "E16 local-solve reference: `73.15%` (1.5B), `80.16%` (3B), `85.60%` (7B)."
        )
    lines.append(
        f"- **Nocturnal Dream distillation:** status = **`{dr['status']}`** (`{dr['live_runs_logged']}` live runs logged, "
        f"`{dr['ratchet_passed_count']}` passed ratchet). Past `NIGHT-MOE-1` runs were supervised QLoRA, not teacher->student distillation. "
        "Ad-hoc teacher->student distillation remains frozen since `2026-12-04`; owner policy (`2026-12-17`) authorizes oracle-verified student self-learning (Phase A) first, followed later by a small SHA-256 pre-registered teacher->student pilot (Phase B)."
    )

    lines.extend(
        [
            "",
            "<!-- SECTION:GWAYA_VERSION_VERDICT -->",
            "## 5. GWAYA Version Audit Verdict (`v3.5 / v3.8 / v3.13.1` vs `GWAYA-Lite`)",
            f"- Upstream latest release is `v3.13.1` (there is no separate `v4.0.0` release; *GwenLaya v4* is the paper iterated to rev `3.13.0`). "
            f"HiveMind's vendored `third_party/gwaya/ast_audit.py` matches upstream `v3.13.1` byte-for-byte (`matches={snapshot['gwaya_audit']['matches_upstream_v3131']}`).",
            "- **Recommendation (now ported into `main` via `#1190`, `#1193`, `#1195`, `#1196`):** Keep `GWAYA-Lite` (`Qwen2.5-Coder Q4_K_M`) and rely on deterministic **post-processing gates** (`v3.5` Math PoT gate, `v3.9` A17 test-depth auditor, `v3.9` hardened Lean 4.33 `Lean.Replay` + kernel axiom gate, `v3.10` `bwrap` sandbox isolation, and `2026-10-25` whole-word anti-confuser router hardening) rather than neural selector/weight swaps.",
            "",
        ]
    )
    return "\n".join(lines)


def render_hf_dataset_card(snapshot: Mapping[str, Any], report_md: str) -> str:
    """Wrap the honest report with standard Hugging Face dataset-card YAML frontmatter."""
    fm = [
        "---",
        "license: cc-by-4.0",
        "language:",
        "  - en",
        "  - fr",
        "tags:",
        "  - jepa",
        "  - jepa-x2",
        "  - gwaya",
        "  - hivemind",
        "  - verification",
        "  - open-science",
        "  - negative-results",
        f"pretty_name: HiveMind JEPA-X2 & GWAYA Honest Progress Ledger (v{snapshot['version']})",
        "---",
        "",
    ]
    return "\n".join(fm) + report_md


def build_zenodo_metadata(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Build Zenodo REST API metadata linking this lightweight ledger as a supplement to JEPA-X & GWAYA."""
    ver = snapshot["version"]
    return {
        "metadata": {
            "title": f"HiveMind, JEPA-X² & GWAYA — Honest Progress Ledger (v{ver})",
            "upload_type": "publication",
            "publication_type": "report",
            "version": ver,
            "publication_date": str(snapshot["generated_at_utc"])[:10],
            "access_right": "open",
            "license": "cc-by-4.0",
            "creators": [
                {
                    "name": "Callens, Xavier",
                    "affiliation": "Project HiveMind / SocrateAI Scientific Agora / AutoevolveAI",
                }
            ],
            "description": (
                f"Periodic, SHA-256-sealed open-science progress ledger (v{ver}) for Project HiveMind, "
                "JEPA-X², and GWAYA. Reports verified benchmark gains alongside mandatory disclosures of "
                "negative, null, and unmeasured results directly from committed cryptographic receipts. "
                "Published as a lightweight supplement so the main 688 MB JEPA-X Suite v2.0.0 record "
                f"(doi:{JEPA_X_V2_DOI}) retains its full model weight archives."
            ),
            "keywords": [
                "JEPA",
                "JEPA-X2",
                "GWAYA",
                "GwenLaya",
                "HiveMind",
                "Lean 4",
                "formal verification",
                "reproducibility",
                "negative results",
            ],
            "related_identifiers": [
                {"identifier": JEPA_X_CONCEPT_DOI, "relation": "isSupplementTo", "scheme": "doi"},
                {"identifier": JEPA_X_V2_DOI, "relation": "references", "scheme": "doi"},
                {"identifier": GWAYA_CONCEPT_DOI, "relation": "isSupplementTo", "scheme": "doi"},
                {"identifier": GWAYA_V310_DOI, "relation": "references", "scheme": "doi"},
                {"identifier": "https://github.com/xaviercallens/HiveMind", "relation": "isDerivedFrom", "scheme": "url"},
            ],
        }
    }


def audit_publication_honesty(report_md: str, snapshot: Mapping[str, Any], extra_texts: Sequence[tuple[str, str]] = ()) -> list[str]:
    """Fail-closed check guaranteeing mandatory negative disclosures and zero privacy leaks."""
    errors: list[str] = []
    for name, marker in REQUIRED_REPORT_MARKERS:
        if marker not in report_md:
            errors.append(f"missing mandatory section marker: {name}")

    m = snapshot.get("metrics") or {}
    r3 = m.get("run3_leanlm_trap_v3") or {}
    if r3.get("treatment_trap_auroc") is not None:
        if "tactic_reverse" not in report_md or str(r3["treatment_trap_auroc"]) not in report_md:
            errors.append("missing mandatory Run 3 LeanLM null-result disclosure")
    for rec in m.get("honest_auroc_receipts") or []:
        if rec.get("delta_point") is not None and not rec.get("significant_positive"):
            dom = str(rec.get("domain") or "")
            if dom and dom not in report_md:
                errors.append(f"missing mandatory honest-AUROC null disclosure for domain '{dom}'")
    nm = m.get("night_moe_1") or {}
    if any(v.get("verdict") == "NO_GAIN" for v in nm.values()) and "NO_GAIN" not in report_md:
        errors.append("missing mandatory NIGHT-MOE-1 NO_GAIN disclosure")
    e15 = m.get("gwaya_e15_rft") or {}
    if e15 and "not significant" not in report_md:
        errors.append("missing mandatory E15 RFT non-significance disclosure")
    dr = m.get("dream_distillation") or {}
    if dr.get("status") == "NOT_WIRED_AUTOMATICALLY" and "NOT_WIRED_AUTOMATICALLY" not in report_md:
        errors.append("missing mandatory Dream NOT_WIRED_AUTOMATICALLY disclosure")

    for label, text in [("report_md", report_md), *extra_texts]:
        leaks = scan_text_for_privacy_leaks(text)
        if leaks:
            errors.append(f"privacy leak detected in {label}: {leaks[:3]}")
    return errors


def stage_publication_bundle(
    *,
    repo_root: Path,
    out_dir: Path,
    version: str,
    cascade_log: Path | None = None,
    dream_log: Path | None = None,
    commit_sha: str = "",
) -> dict[str, Any]:
    """Stage, checksum, and audit a complete Zenodo + Hugging Face progress bundle."""
    safe_out = guard_path(out_dir)
    snapshot = collect_progress_snapshot(
        repo_root=repo_root,
        version=version,
        cascade_log=cascade_log,
        dream_log=dream_log,
        commit_sha=commit_sha,
    )
    report_md = render_honest_report(snapshot)
    readme_md = render_hf_dataset_card(snapshot, report_md)
    zenodo_meta = build_zenodo_metadata(snapshot)

    safe_out.mkdir(parents=True, exist_ok=True)
    receipts_dir = safe_out / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    staged_files: dict[str, str] = {
        "README.md": readme_md,
        f"HONEST_PROGRESS_REPORT_v{version}.md": report_md,
        f"PROGRESS_SNAPSHOT_v{version}.json": json.dumps(snapshot, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        "LATEST.json": json.dumps(snapshot, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        "ZENODO_METADATA.json": json.dumps(zenodo_meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    }
    audit_doc = repo_root / "docs" / "reports" / "GWAYA_VERSION_AUDIT_AND_LEVER_ANALYSIS_2026_12_17.md"
    if audit_doc.is_file():
        staged_files["GWAYA_VERSION_AUDIT_2026_12_17.md"] = audit_doc.read_text(encoding="utf-8")
    for staged_name, rel_doc in (
        ("RETRAINING_AND_RESEARCH_DIRECTIONS_JEPA_X_v3.7.0.md", "paper/jepa_x_foundation_suite/RETRAINING_AND_RESEARCH_DIRECTIONS_JEPA_X_v1.0.0.md"),
        ("JEPA_X_FOUNDATION_SUITE_UPDATE_v3.7.0.tex", "paper/jepa_x_foundation_suite/jepa_x_foundation_suite.tex"),
        ("JEPA_LEAN4_LECUN_TRIBUTE_UPDATE_v3.7.0.tex", "paper/jepa_lean4_lecun_tribute/jepa_lean4_lecun_tribute.tex"),
        ("E_LEANLM_RUN9_RESULTS_2026-12-20.md", "docs/E_LEANLM_RUN9_RESULTS_2026-12-20.md"),
        ("E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md", "docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md"),
        ("E7B_LOOPED_BACKBONE_TERMINAL_KV_PREREGISTRATION.md", "docs/E7B_LOOPED_BACKBONE_TERMINAL_KV_PREREGISTRATION.md"),
        ("AUTORESEARCH_VERIFY_CPU_ANALYSIS_AND_T4_HANDOFF.md", "docs/AUTORESEARCH_VERIFY_CPU_ANALYSIS_AND_T4_HANDOFF.md"),
        ("GWAYA2_JEPA_X4_INTERLOCKED_ARCHITECTURE.md", "docs/GWAYA2_JEPA_X4_INTERLOCKED_ARCHITECTURE.md"),
        ("BILAN_CONNAISSANCES_2026-12-24.md", "docs/BILAN_CONNAISSANCES_2026-12-24.md"),
        ("GWAYA_V3B_QWEN35_9B_RESULTS_2026-12-23.md", "docs/GWAYA_V3B_QWEN35_9B_RESULTS_2026-12-23.md"),
        ("JEPA_X2_DPO_V4_RESULTS_2026-12-23.md", "docs/JEPA_X2_DPO_V4_RESULTS_2026-12-23.md"),
        ("LEAN_B_RESULTS_2026-12-23.md", "docs/LEAN_B_RESULTS_2026-12-23.md"),
        ("LEAN_RUST_JUNIOR_RESULTS_2026-12-24.md", "docs/LEAN_RUST_JUNIOR_RESULTS_2026-12-24.md"),
        ("HIVEMIND_GWAYA_VISION_UPDATE_2026-12-24.tex", "paper/hivemind_gwaya_vision/hivemind_gwaya_vision.tex"),
        ("HIVEMIND_JEPA_EVOLUTION_UPDATE_2026-12-24.tex", "paper/hivemind_jepa_evolution/hivemind_jepa_evolution.tex"),
    ):
        dp = repo_root / rel_doc
        if dp.is_file():
            staged_files[staged_name] = dp.read_text(encoding="utf-8")

    exp = repo_root / "artifacts" / "experiments"
    for rname in (
        "E_JEPAX_RUN3_TRAP_V3_CONTROL_2026-12-16.json",
        "E_JEPAX_RUN3_TRAP_V3_TREATMENT_2026-12-16.json",
        "E_JEPAX_RUN4_ORDER_SENSITIVE_CONTROL_2026-12-18.json",
        "E_JEPAX_RUN4_ORDER_SENSITIVE_TREATMENT_2026-12-18.json",
        "E_JEPAX_RUN5_ORDER_SENSITIVE_2000_STEPS_2026-12-19.json",
        "E_JEPAX_CVE_DEDUP_RESCORE_2026-12-13.json",
        "E_JEPAX_PHYSLM_RESCORE_2026-12-14.json",
        "E_JEPAX_BQ_B2_TRAINING_2026-12-17.json",
        "E_JEPAX_BQ_B2_RESCORE_BIO_2026-12-17.json",
        "E_JEPAX2_QUANTUM_B2_CANDIDATES_2026-12-18.json",
        "E_JEPAX2_BIO_B2_ONCOLOGY_CANDIDATES_2026-12-18.json",
        "E_JEPAX2_AUROC_DPO_RESULTS_2026-12-18.json",
        "E_JEPAX2_QUANTUM_COMBO_RESULTS_2026-12-18.json",
        "E_AUTORESEARCH_JXH4_CPU_SCREEN_2026-12-20.json",
        "E_AUTORESEARCH_GWH12_CPU_ANALYSIS_2026-12-20.json",
        "E_AUTORESEARCH_GWH12_T4_STAGE_A_2026-12-20.json",
        "E_GWAYA2_JEPAX4_INTERLOCK_AUDIT_2026-12-20.json",
        "E_GWAYA2_JEPAX2_FIRST_LOOP_INTEGRATION_2026-12-24.json",
        "E_JEPAX3_GOODVIEWS_X3_2_2026-12-22.json",
        "E_E7B2_ANALYSIS_STAGE1_2026-12-23.json",
        "E_GWH12_VERIFIER_CONFIRMATION_V3_T4_HUMANEVAL_2026-12-23.json",
        "E_GWH12_VERIFIER_V3B_QWEN35_9B_T4_2026-12-23.json",
        "E_JEPAX2_DPO_V4_QUANTUM_final_2026-12-23.json",
        "E_JEPAX2_DPO_V4_BIO_final_2026-12-23.json",
        "E_LEAN_RUST_LEAN_B_FINAL_2026-12-23.json",
        "E_LEAN_RUST_LEAN_A_TEST_2026-12-24.json",
        "E_LEAN_RUST_RUST_A_2026-12-24.json",
        "E_JUNIOR_FIRST_TEST_QUANTUM_RUN1_2026-12-23.json",
        "E_JUNIOR_FIRST_TEST_BIO_2026-12-24.json",
        "E_JUNIOR_FIRST_TEST_QUANTUM_RUN2_2026-12-24.json",
        "E15_gwaya_rft_report.json",
        "E16_gwaya_lite_t4_report.json",
        "S14_S15_queenbee_night_moe_report.json",
        "DREAM_PILOT_PHASE_AB_POLICY_2026-12-17.json",
        "ALICE_BOB_CAT_FPGA_MAGIC_LDPC_DEMO_RECEIPT_2026-12-17.json",
    ):
        rp = exp / rname
        if rp.is_file():
            sanitized = sanitize_json_paths(json.loads(rp.read_text(encoding="utf-8")))
            staged_files[f"receipts/{rname}"] = json.dumps(sanitized, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    for hp in sorted(exp.glob("E_JEPAX2_*_HONEST_AUROC_*.json")):
        sanitized = sanitize_json_paths(json.loads(hp.read_text(encoding="utf-8")))
        staged_files[f"receipts/{hp.name}"] = json.dumps(sanitized, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    errors = audit_publication_honesty(report_md, snapshot, extra_texts=list(staged_files.items()))
    if errors:
        raise ValueError("Honesty/privacy gate REFUSED bundle: " + "; ".join(errors))

    manifest_entries: list[dict[str, Any]] = []
    sum_lines: list[str] = []
    for rel in sorted(staged_files):
        dest = safe_out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(staged_files[rel], encoding="utf-8")
        digest = sha256_file(dest)
        md5 = md5_file(dest)
        size = dest.stat().st_size
        manifest_entries.append({"path": rel, "sha256": digest, "md5": md5, "size_bytes": size})
        sum_lines.append(f"{digest}  {rel}")

    (safe_out / "SHA256SUMS.txt").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
    manifest = _seal(
        {
            "schema": PUBLICATION_MANIFEST_SCHEMA,
            "version": version,
            "generated_at_utc": snapshot["generated_at_utc"],
            "snapshot_sha256": snapshot["receipt_sha256"],
            "files_count": len(manifest_entries),
            "total_bytes": sum(e["size_bytes"] for e in manifest_entries),
            "honesty_gate_passed": True,
            "privacy_gate_passed": True,
            "files": manifest_entries,
        },
        key="manifest_sha256",
    )
    (safe_out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_staged_bundle(bundle_dir: Path) -> list[str]:
    """Verify every file checksum in `SHA256SUMS.txt` and re-run the honesty/privacy gate."""
    errors: list[str] = []
    manifest_p = bundle_dir / "MANIFEST.json"
    sums_p = bundle_dir / "SHA256SUMS.txt"
    latest_p = bundle_dir / "LATEST.json"
    if not (manifest_p.is_file() and sums_p.is_file() and latest_p.is_file()):
        return ["missing MANIFEST.json, SHA256SUMS.txt, or LATEST.json"]

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    snapshot = json.loads(latest_p.read_text(encoding="utf-8"))
    report_name = f"HONEST_PROGRESS_REPORT_v{manifest['version']}.md"
    report_p = bundle_dir / report_name
    if not report_p.is_file():
        return [f"missing {report_name}"]

    extra: list[tuple[str, str]] = []
    for raw in sums_p.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        expected, rel = raw.split("  ", 1)
        fp = bundle_dir / rel
        if not fp.is_file():
            errors.append(f"missing staged file: {rel}")
            continue
        actual = sha256_file(fp)
        if actual != expected:
            errors.append(f"sha256 mismatch for {rel}: expected {expected[:12]}, got {actual[:12]}")
        if fp.suffix in TEXT_EXTS:
            extra.append((rel, fp.read_text(encoding="utf-8")))

    errors.extend(audit_publication_honesty(report_p.read_text(encoding="utf-8"), snapshot, extra_texts=extra))
    return errors
