# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Validation tests for JEPA-LeanLM Ollama CPU harness, sealed receipt, and GCP Cloud Run scale-to-zero bundle."""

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
GCP_DEPLOY_DIR = REPO_ROOT / "deploy" / "gcp_jepa_leanlm_cpu"
RECEIPT_PATH = REPO_ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_OLLAMA_CPU_VALIDATION_RECEIPT.json"
GUIDE_PATH = REPO_ROOT / "docs" / "JEPA_LEANLM_OLLAMA_CPU_AND_GCP_GUIDE.md"
LOCAL_SCRIPT_PATH = SCRIPTS_DIR / "deploy_jepa_leanlm_local_cpu.sh"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_ollama_cpu_prompt_builder_and_adversarial_triaxial_controls() -> None:
    mod = _load_mod(
        "validate_jepa_leanlm_ollama_cpu_test",
        SCRIPTS_DIR / "validate_jepa_leanlm_ollama_cpu.py",
    )

    prompt = mod.build_raw_lean4_tactic_prompt("theorem t (n : Nat) : n + 0 = n")
    assert "```lean4" in prompt and ":= by\n  " in prompt
    with pytest.raises(ValueError, match="non-empty"):
        mod.build_raw_lean4_tactic_prompt("   ")

    controls = mod.run_adversarial_triaxial_controls()
    assert controls["controls_total"] == 5
    assert controls["controls_rejected"] == 5
    assert controls["all_rejected"] is True


def test_sealed_ollama_cpu_validation_receipt_integrity() -> None:
    assert RECEIPT_PATH.is_file(), "Missing JEPA_LEANLM_OLLAMA_CPU_VALIDATION_RECEIPT.json"
    mod = _load_mod(
        "validate_jepa_leanlm_ollama_cpu_receipt",
        SCRIPTS_DIR / "validate_jepa_leanlm_ollama_cpu.py",
    )

    rec = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert rec["schema"] == "hivemind.jepa_leanlm.ollama_cpu_validation_receipt/1"
    assert rec["validation_passed"] is True
    assert "CPU_ONLY" in rec["runtime_mode"]
    assert rec["adversarial_triaxial_controls"]["all_rejected"] is True
    assert rec["fastapi_endpoint_checks"]["reachable"] is True
    assert rec["fastapi_endpoint_checks"]["prove_v2_audit_passed"] is True
    assert "jepa-leanlm:v3" in rec["models_evaluated"]
    assert "jepa-leanlm-7b:v3" in rec["models_evaluated"]
    for tag, rep in rec["models_evaluated"].items():
        assert rep["num_gpu"] == 0, tag
        assert rep["tasks_total"] == 5 and rep["triaxial_audit_passed"] == 5, tag
        assert rep["mean_eval_tok_per_s"] > 0.0, tag

    recomputed = mod.seal_receipt({k: v for k, v in rec.items() if k != "receipt_sha256"})["receipt_sha256"]
    assert rec["receipt_sha256"] == recomputed


def test_gcp_cloud_run_bundle_enforces_min_scale_zero_and_cost_governance() -> None:
    service_yaml = (GCP_DEPLOY_DIR / "service.yaml").read_text(encoding="utf-8")
    dockerfile = (GCP_DEPLOY_DIR / "Dockerfile").read_text(encoding="utf-8")
    deploy_sh = GCP_DEPLOY_DIR / "deploy.sh"
    entrypoint_sh = GCP_DEPLOY_DIR / "entrypoint.sh"

    # AGENTS.md Section 2 FinOps invariants: minScale=0, bounded maxScale, cpu-throttling, startup-cpu-boost, 0 GPU
    assert 'autoscaling.knative.dev/minScale: "0"' in service_yaml
    assert 'autoscaling.knative.dev/maxScale: "2"' in service_yaml
    assert 'run.googleapis.com/cpu-throttling: "true"' in service_yaml
    assert 'run.googleapis.com/startup-cpu-boost: "true"' in service_yaml
    assert 'run.googleapis.com/execution-environment: gen2' in service_yaml
    assert 'OLLAMA_NUM_GPU="0"' in dockerfile
    assert 'CUDA_VISIBLE_DEVICES=""' in dockerfile

    for sh in (deploy_sh, entrypoint_sh, LOCAL_SCRIPT_PATH):
        res_syntax = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
        assert res_syntax.returncode == 0, f"bash -n failed for {sh}: {res_syntax.stderr}"

    for profile, expected_mem, expected_max in (("1.5b", "memory=4Gi", "max-instances=2"), ("7b", "memory=8Gi", "max-instances=1")):
        dry = subprocess.run(
            ["bash", str(deploy_sh), "--dry-run", "--profile", profile],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry.returncode == 0, f"deploy.sh --dry-run failed: {dry.stderr}"
        assert "min-instances=0" in dry.stdout
        assert expected_max in dry.stdout
        assert expected_mem in dry.stdout
        assert "cpu-throttling=true" in dry.stdout
        assert "cpu-boost=true" in dry.stdout


def test_ollama_cpu_docs_and_deploy_files_have_zero_private_tokens() -> None:
    pub = _load_mod("publish_jepa_x_model_bundle_hf_gcp", SCRIPTS_DIR / "publish_jepa_x_model_bundle_hf.py")
    private_re = re.compile(
        "|".join(["Elen" + "chus", "Lean" + "Flow", "nSymbo" + "Coder", "attention" + "matter", "Optimal" + "Energy", "Numer" + "ica", "runux-" + "ai-runtime"]),
        re.IGNORECASE,
    )
    targets = [
        GUIDE_PATH,
        RECEIPT_PATH,
        LOCAL_SCRIPT_PATH,
        SCRIPTS_DIR / "validate_jepa_leanlm_ollama_cpu.py",
        GCP_DEPLOY_DIR / "Dockerfile",
        GCP_DEPLOY_DIR / "entrypoint.sh",
        GCP_DEPLOY_DIR / "service.yaml",
        GCP_DEPLOY_DIR / "deploy.sh",
        Path(__file__),
    ]
    for path in targets:
        assert path.is_file(), f"Missing file: {path}"
        txt = path.read_text(encoding="utf-8")
        assert pub.PRIVATE_TOKEN_RE.findall(txt) == [], f"PRIVATE_TOKEN_RE hit in {path}"
        assert private_re.findall(txt) == [], f"Private repo token hit in {path}"
