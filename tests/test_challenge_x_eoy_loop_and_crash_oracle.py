# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for CHALLENGE-X1..X4 EOY daily loop, dynamic workflow, Lean T27-T28 & Crash Oracle."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hivemind.jepa.crash_elastoplastic_oracle import (  # noqa: E402
    CRASH_ORACLE_TASKS,
    audit_crash_trajectory_invariants,
    integrate_elastoplastic_crash_chain,
    verify_all_crash_tasks,
)

GOALS_PATH = REPO_ROOT / "artifacts" / "experiments" / "CHALLENGE_X_EOY_2026_GOALS.json"
DAILY_RECEIPT_PATH = REPO_ROOT / "artifacts" / "experiments" / "CHALLENGE_X_DAILY_LOOP_RECEIPT.json"
LOOP_SCRIPT_PATH = REPO_ROOT / "scripts" / "run_challenge_x_daily_loop.py"
WF_JSON_PATH = REPO_ROOT / "workflows" / "challenge_x_end_of_year_workflow.json"
WF_PY_PATH = REPO_ROOT / "workflows" / "challenge_x_end_of_year_workflow.py"
LEAN_SPEC_PATH = REPO_ROOT / "lean4" / "JepaLeanMMLeCunSpec.lean"
ORACLE_MOD_PATH = REPO_ROOT / "src" / "hivemind" / "jepa" / "crash_elastoplastic_oracle.py"
PUBLISHER_PATH = REPO_ROOT / "scripts" / "publish_jepa_x_model_bundle_hf.py"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_crash_elastoplastic_oracle_8way_and_invariants() -> None:
    res = verify_all_crash_tasks()
    assert res["tasks_total"] == len(CRASH_ORACLE_TASKS) == 8
    assert res["reference_passed"] == 8
    assert res["decoy_rejected"] == 8
    assert res["all_verified"] is True

    # Degenerate zero-length initial spring branch check (still energy-balanced)
    traj_zero = integrate_elastoplastic_crash_chain(
        masses=np.array([10.0, 10.0], dtype=np.float64),
        x0_m=np.zeros((2, 3), dtype=np.float64),
        v0_mps=np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
        k_el=1.0e4,
        alpha_hardening=0.1,
        delta_y=0.05,
        dt=1e-4,
        steps=10,
    )
    audit_zero = audit_crash_trajectory_invariants(traj_zero, require_plastic_yield=False)
    assert audit_zero["passed"] is True


def test_eoy_goals_lean_t27_t28_and_daily_loop(tmp_path: Path) -> None:
    goals = json.loads(GOALS_PATH.read_text(encoding="utf-8"))
    assert goals["schema"] == "hivemind.jepa_x.challenge_x_eoy_goals/1"
    assert [w["window_id"] for w in goals["windows"]] == ["W1", "W2", "W3", "W4"]
    for cid in ("CHALLENGE-X1", "CHALLENGE-X2", "CHALLENGE-X3", "CHALLENGE-X4"):
        assert cid in goals["challenges"]
        assert len(goals["challenges"][cid]["milestones"]) == 3

    lean_txt = LEAN_SPEC_PATH.read_text(encoding="utf-8")
    assert "theorem sparse_topk_router_preserves_protected_subspace" in lean_txt
    assert "theorem orthogonal_specialist_gram_cross_term_vanishes" in lean_txt
    assert "theorem welch_grassmann_frame_packing_bound" in lean_txt
    assert "theorem crowded_subspace_forces_nonzero_coherence" in lean_txt

    loop_mod = _load_mod("run_challenge_x_daily_loop", LOOP_SCRIPT_PATH)
    pause_sentinel = tmp_path / "PAUSE"
    pause_sentinel.write_text("paused", encoding="utf-8")
    paused_res = loop_mod.run_daily_loop(pause_sentinel=pause_sentinel)
    assert paused_res["status"] == "PAUSED_BY_SENTINEL"

    receipt = json.loads(DAILY_RECEIPT_PATH.read_text(encoding="utf-8"))
    assert receipt["schema"] == "hivemind.jepa_x.challenge_x_daily_loop_receipt/1"
    assert receipt["status"] == "OK"
    assert receipt["gpu_vram_used_by_loop_mib"] == 0
    assert receipt["challenge_x1_lean_spec"]["zero_sorry_clean"] is True
    assert receipt["challenge_x1_lean_spec"]["has_t29_welch_grassmann"] is True
    assert receipt["challenge_x1_lean_spec"]["has_t30_crowded_coherence"] is True
    assert receipt["challenge_x2_reachy_lerobot"]["all_safe"] is True
    assert receipt["challenge_x3_crash_oracle"]["all_verified"] is True
    assert receipt["milestone_status"]["M1.1_lean_t27_t28"] == "ACHIEVED"
    assert receipt["milestone_status"]["M1.2_lean_welch_grassmann_t29_t30"] == "ACHIEVED"
    assert receipt["milestone_status"]["M2.1_reachy_12ep_lerobot"] == "ACHIEVED"
    assert receipt["milestone_status"]["M3.1_crash_elastoplastic_8tasks"] == "ACHIEVED"


def test_challenge_x_workflow_schema_and_zero_private_tokens() -> None:
    wf_json = json.loads(WF_JSON_PATH.read_text(encoding="utf-8"))
    assert wf_json["name"] == "challenge_x_end_of_year_workflow"
    assert wf_json["entry"] == "challenge_x_end_of_year_workflow.py"
    assert wf_json["args"]["properties"]["unlock_t4"]["default"] is False

    wf_src = WF_PY_PATH.read_text(encoding="utf-8")
    ast.parse(wf_src, feature_version=(3, 11))
    for prim in ("phase(", "agent(", "parallel(", "log("):
        assert prim in wf_src

    pub = _load_mod("publish_jepa_x_model_bundle_hf", PUBLISHER_PATH)
    private_repo_tokens = (
        "Elen" + "chus",
        "Lean" + "Flow",
        "nSymbo" + "Coder",
        "attention" + "matter",
        "Optimal" + "Energy",
        "Numer" + "ica",
        "runux-" + "ai-runtime",
    )
    private_re = re.compile("|".join(private_repo_tokens), re.IGNORECASE)
    for target in (
        GOALS_PATH,
        DAILY_RECEIPT_PATH,
        LOOP_SCRIPT_PATH,
        WF_JSON_PATH,
        WF_PY_PATH,
        ORACLE_MOD_PATH,
        Path(__file__),
    ):
        txt = target.read_text(encoding="utf-8")
        assert pub.PRIVATE_TOKEN_RE.findall(txt) == []
        assert private_re.findall(txt) == []
