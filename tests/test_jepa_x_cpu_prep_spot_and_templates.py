# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for local CPU Lean 4 dedup/Trap v3 prep, self-destructing GCP Spot T4/L4 scripts, and reusable JEPA-X templates."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
TEMPLATES_DIR = REPO_ROOT / "templates" / "jepa_x"
SPOT_LAUNCHER = SCRIPTS_DIR / "run_ephemeral_gcp_spot_posttrain.sh"
SPOT_WORKER = REPO_ROOT / "deploy" / "gcp_spot_posttrain" / "startup_worker.sh"
CPU_PREP_RECEIPT = REPO_ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_TRAP_V3_CPU_PREP_RECEIPT.json"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_lean4_content_deduplication_strips_comments_and_version_duplicates(tmp_path: Path) -> None:
    prep = _load_mod(
        "dedup_lean4_and_train_trap_v3_cpu_test",
        SCRIPTS_DIR / "dedup_lean4_and_train_trap_v3_cpu.py",
    )

    # Two different Mathlib copies with identical theorem + near-duplicate + a sorry theorem that must be skipped
    (tmp_path / "v1.lean").write_text(
        "/- block comment\ntheorem fake_in_comment : True := by trivial\n-/\n"
        "-- line comment theorem fake_line : True := by trivial\n"
        "theorem add_zero_v (n : Nat) : n + 0 = n := by\n  omega\n\n"
        "theorem incomplete_skip (n : Nat) : n = n := by\n  sorry\n",
        encoding="utf-8",
    )
    (tmp_path / "v2.lean").write_text(
        "theorem add_zero_v (n : Nat) : n + 0 = n := by\n  omega\n\n"
        "theorem mul_one_v (n : Nat) : n * 1 = n := by\n  simp\n",
        encoding="utf-8",
    )

    kept, stats = prep.collect_and_deduplicate_lean_corpus([tmp_path])
    assert stats["files_scanned"] == 2
    assert stats["raw_complete_theorems"] == 3
    assert stats["exact_duplicates_removed"] == 1
    assert stats["unique_theorems_kept"] == 2
    assert {r["name"] for r in kept} == {"add_zero_v", "mul_one_v"}


def test_sealed_cpu_prep_receipt_integrity() -> None:
    assert CPU_PREP_RECEIPT.is_file()
    prep = _load_mod(
        "dedup_lean4_and_train_trap_v3_cpu_rec",
        SCRIPTS_DIR / "dedup_lean4_and_train_trap_v3_cpu.py",
    )
    rec = json.loads(CPU_PREP_RECEIPT.read_text(encoding="utf-8"))
    assert rec["schema"] == "hivemind.jepa_leanlm.trap_v3_cpu_prep_receipt/1"
    assert rec["deduplication_stats"]["unique_theorems_kept"] >= 100
    assert rec["trap_v3_cpu_training"]["selection_protocol"] == "validation_only_single_final_test"
    assert rec["target_socrateai_datalake_uri"].startswith("gs://socrateai-datalake-gen-lang-client-0625573011/")
    recomputed = prep.seal_receipt({k: v for k, v in rec.items() if k != "receipt_sha256"})["receipt_sha256"]
    assert rec["receipt_sha256"] == recomputed


def test_ephemeral_spot_t4_l4_launcher_enforces_finops_and_self_destruct() -> None:
    for sh in (SPOT_LAUNCHER, SPOT_WORKER):
        syn = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
        assert syn.returncode == 0, syn.stderr

    launcher_txt = SPOT_LAUNCHER.read_text(encoding="utf-8")
    worker_txt = SPOT_WORKER.read_text(encoding="utf-8")
    assert "--provisioning-model=SPOT" in launcher_txt
    assert "--instance-termination-action=DELETE" in launcher_txt
    assert "--max-run-duration=" in launcher_txt
    assert "allUsers" in launcher_txt and "allAuthenticatedUsers" in launcher_txt
    assert "socrateai-datalake-gen-lang-client-0625573011" in launcher_txt
    assert "trap self_destruct EXIT" in worker_txt
    assert "gcloud compute instances delete" in worker_txt

    for gpu, machine in (("t4", "n1-standard-4"), ("l4", "g2-standard-4")):
        dry = subprocess.run(
            ["bash", str(SPOT_LAUNCHER), "--dry-run", "--gpu", gpu, "--domain", "lean4", "--scale", "7b"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry.returncode == 0, dry.stderr
        assert machine in dry.stdout
        assert "SPOT (termination=DELETE" in dry.stdout
        assert "gs://socrateai-datalake-gen-lang-client-0625573011/hivemind_la_ruche_vault/jepa_x/runs/" in dry.stdout

    bad_hours = subprocess.run(
        ["bash", str(SPOT_LAUNCHER), "--dry-run", "--max-hours", "12"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_hours.returncode == 2


def test_reusable_training_and_inference_templates_execute_cleanly(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    train_tpl = _load_mod("train_p0_specialist_template", TEMPLATES_DIR / "train_p0_specialist_template.py")
    out_rec = tmp_path / "tpl_receipt.json"
    rc = train_tpl.main(["--domain", "unit_test_domain", "--steps", "36", "--out-receipt", str(out_rec)])
    assert rc == 0
    rec = json.loads(out_rec.read_text(encoding="utf-8"))
    assert rec["all_promotion_gates_passed"] is True
    assert rec["p0_annihilation_norm"] < 1e-5
    assert rec["rankme_effective_dim"] > 20.0
    assert rec["collapsed_dims_pct"] == 0.0
    assert rec["selection_protocol"] == "validation_only_single_final_test"

    inf_tpl = _load_mod("inference_ollama_and_api_template", TEMPLATES_DIR / "inference_ollama_and_api_template.py")
    prompt = inf_tpl.build_raw_lean4_prompt("theorem demo (n : Nat) : n + 0 = n")
    assert "```lean4" in prompt and ":= by\n  " in prompt
    with pytest.raises(ValueError, match="non-empty"):
        inf_tpl.build_raw_lean4_prompt("  ")


def test_templates_and_spot_scripts_have_zero_private_tokens() -> None:
    pub = _load_mod("publish_jepa_x_model_bundle_hf_tpl", SCRIPTS_DIR / "publish_jepa_x_model_bundle_hf.py")
    private_re = re.compile(
        "|".join(["Elen" + "chus", "Lean" + "Flow", "nSymbo" + "Coder", "attention" + "matter", "Optimal" + "Energy", "Numer" + "ica", "runux-" + "ai-runtime"]),
        re.IGNORECASE,
    )
    targets = [
        SCRIPTS_DIR / "dedup_lean4_and_train_trap_v3_cpu.py",
        SCRIPTS_DIR / "audit_run6f_v2_split_overlap.py",
        SPOT_LAUNCHER,
        SPOT_WORKER,
        CPU_PREP_RECEIPT,
        REPO_ROOT / "artifacts" / "experiments" / "E_JEPAX_RUN6F_V2_SPLIT_OVERLAP_AUDIT_2026-12-14.json",
        TEMPLATES_DIR / "README.md",
        TEMPLATES_DIR / "training_config_template.yaml",
        TEMPLATES_DIR / "train_p0_specialist_template.py",
        TEMPLATES_DIR / "inference_ollama_and_api_template.py",
        TEMPLATES_DIR / "Modelfile.jepa_specialist.template",
        TEMPLATES_DIR / "gcp_spot_job_template.env",
        Path(__file__),
    ]
    for path in targets:
        assert path.is_file(), f"Missing file: {path}"
        txt = path.read_text(encoding="utf-8")
        assert pub.PRIVATE_TOKEN_RE.findall(txt) == [], f"PRIVATE_TOKEN_RE hit in {path}"
        assert private_re.findall(txt) == [], f"Private repo token hit in {path}"


def test_run6f_v2_split_overlap_audit_and_post_audit_publishers() -> None:
    audit_mod = _load_mod(
        "audit_run6f_v2_split_overlap_test",
        SCRIPTS_DIR / "audit_run6f_v2_split_overlap.py",
    )
    receipt_path = REPO_ROOT / "artifacts" / "experiments" / "E_JEPAX_RUN6F_V2_SPLIT_OVERLAP_AUDIT_2026-12-14.json"
    assert receipt_path.is_file()
    sealed = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert sealed["schema"] == "hivemind.jepa_x.run6f_v2_split_overlap_audit/1"
    assert sealed["verdict"] == "OVERLAP_CONFIRMED_INDEPENDENT_SEEDS"
    assert sealed["public_sources_present_in_run6f"] == sealed["public_sources_total_in_v2"] == 8
    assert sealed["repo_local_hivemind_spec_lean4_verification"]["eligible_v2_heldout_in_run6f_train"] >= 15

    live = audit_mod.run_overlap_audit()
    assert live["verdict"] == sealed["verdict"]
    assert live["repo_local_hivemind_spec_lean4_verification"] == sealed["repo_local_hivemind_spec_lean4_verification"]

    ollama_txt = (SCRIPTS_DIR / "publish_jepa_x_ollama.py").read_text(encoding="utf-8")
    hf_txt = (SCRIPTS_DIR / "publish_jepa_x_v2_loop_and_goals_hf.py").read_text(encoding="utf-8")
    assert "0.919 LeanTrap AUROC" not in ollama_txt
    assert "Composite 94.84/100 (Owner-Approved)" not in ollama_txt
    assert "85.48" in ollama_txt and "0.6085" in ollama_txt
    assert '"Run8F_RankMe_and_LeanTrap_AUROC": "106.2 / 0.9187"' not in hf_txt
    assert "85.48" in hf_txt and "0.6085" in hf_txt and "0.9257" in hf_txt

