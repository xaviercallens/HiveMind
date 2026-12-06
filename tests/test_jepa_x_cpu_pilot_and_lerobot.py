# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU unit tests for JEPA-ControlLM verifier, CPU scaling pilot, LeRobot & LeCun PDF."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTROLLM_PATH = REPO_ROOT / "scripts" / "controllm_dynamics_oracle_verifier.py"
PILOT_SCRIPT_PATH = REPO_ROOT / "scripts" / "run_jepa_x_cpu_hypotheses_pilot.py"
PUBLISHER_PATH = REPO_ROOT / "scripts" / "publish_jepa_x_model_bundle_hf.py"
RECEIPT_PATH = REPO_ROOT / "artifacts" / "experiments" / "JEPA_X_CPU_HYPOTHESES_PILOT_RECEIPT.json"
PLAN_PATH = REPO_ROOT / "JEPAXatacaleplan.md"
TEX_PATH = REPO_ROOT / "paper" / "jepa_x_foundation_suite" / "jepa_x_at_scale_lecun_proposal.tex"
PDF_PATH = REPO_ROOT / "paper" / "jepa_x_foundation_suite" / "jepa_x_at_scale_lecun_proposal.pdf"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_controllm_dynamics_oracle_verifier_all_tasks() -> None:
    mod = _load_module("controllm_dynamics_oracle_verifier", CONTROLLM_PATH)
    res = mod.verify_all()
    assert res["tasks_total"] == 12
    assert res["reference_passed"] == 12
    assert res["vulnerable_rejected"] == 12
    assert res["all_verified"] is True
    domains = {row["family"] for row in res["results"]}
    assert "lerobot_so101" in domains
    assert "lerobot_pusht" in domains


def test_sigreg_epps_pulley_loss_favors_standard_gaussian() -> None:
    mod = _load_module("run_jepa_x_cpu_hypotheses_pilot", PILOT_SCRIPT_PATH)
    torch.manual_seed(42)
    z_gauss = torch.randn(128, 32)
    z_dead = torch.zeros(128, 32)
    z_wide = 5.0 * torch.randn(128, 32)
    loss_gauss = float(mod.sigreg_epps_pulley_loss(z_gauss).item())
    loss_dead = float(mod.sigreg_epps_pulley_loss(z_dead).item())
    loss_wide = float(mod.sigreg_epps_pulley_loss(z_wide).item())
    assert loss_gauss >= 0.0
    assert loss_gauss < loss_dead
    assert loss_gauss < loss_wide


def test_cpu_hypotheses_pilot_receipt_integrity_and_metrics() -> None:
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert receipt["schema"] == "hivemind.jepa_x.cpu_hypotheses_pilot_receipt/1"
    assert receipt["gpu_vram_mib"] == 0
    assert receipt["seeds"] == [42, 137, 2026]

    recorded_sha = receipt["receipt_sha256"]
    payload_no_sha = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    recomputed_sha = hashlib.sha256(
        json.dumps(payload_no_sha, sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert recomputed_sha == recorded_sha

    e3_modes = receipt["experiments"]["E_CPU_3_ALPHAEDIT_MULTILAYER_KEY_DRIFT"]["modes"]
    drift_seq = e3_modes["sequential_p0_bottom_up"]["disjoint_rel_drift"]["mean"]
    drift_sim = e3_modes["simultaneous_p0"]["disjoint_rel_drift"]["mean"]
    drift_unproj = e3_modes["unprojected"]["disjoint_rel_drift"]["mean"]
    assert drift_seq < drift_sim < drift_unproj

    e4 = receipt["experiments"]["E_CPU_4_REAL_7B_SUBSPACE_CROWDING_N24"]
    assert e4["real_7b_checkpoints_loaded"] == 6
    n24 = e4["scaling_by_N"]["24"]
    assert n24["mean_target_cosine_sparse_top2"] > n24["mean_target_cosine_uniform_t23"]
    assert n24["mean_target_cosine_sparse_top2"] > 0.9


def test_lecun_proposal_pdf_and_lerobot_plan_sections_zero_private_tokens() -> None:
    assert PDF_PATH.exists()
    assert PDF_PATH.read_bytes().startswith(b"%PDF-")

    plan_txt = PLAN_PATH.read_text(encoding="utf-8")
    tex_txt = TEX_PATH.read_text(encoding="utf-8")
    for doc in (plan_txt, tex_txt):
        normalized = doc.replace(r"\_", "_")
        for required in (
            "LeRobot",
            "SO-101",
            "Reachy Mini",
            "PROTO-R1",
            "PROTO-R2",
            "PROTO-R3",
            "E_CPU_4",
        ):
            assert required in normalized

    pub = _load_module("publish_jepa_x_model_bundle_hf", PUBLISHER_PATH)
    private_repo_tokens = (
        "Elen" + "chus",
        "Lean" + "Flow",
        "nSymbo" + "Coder",
        "attention" + "matter",
        "Optimal" + "Energy",
        "Numer" + "ica",
        "runux-" + "ai-runtime",
    )
    private_repo_re = re.compile("|".join(private_repo_tokens), re.IGNORECASE)

    for target in (
        PLAN_PATH,
        TEX_PATH,
        CONTROLLM_PATH,
        PILOT_SCRIPT_PATH,
        RECEIPT_PATH,
        Path(__file__),
    ):
        txt = target.read_text(encoding="utf-8")
        assert pub.PRIVATE_TOKEN_RE.findall(txt) == []
        assert private_repo_re.findall(txt) == []
