# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Regression tests for Run 4 eval-pool patching across Run 5-8, arm isolation, and --backbone forwarding."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN4_SCRIPT = REPO_ROOT / "scripts" / "run_jepa_leanlm_run4_order_sensitive_t4.py"
DPO_SCRIPT = REPO_ROOT / "scripts" / "train_jepa_x2_nearmiss_dpo_t4.py"
RFT_SCRIPT = REPO_ROOT / "scripts" / "train_gwaya_rft_v2_t4.py"


def _load_run4() -> types.ModuleType:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location("_test_run4_driver", RUN4_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_run4_patches_all_run5_to_run8_pool_modules_and_isolates_arms(tmp_path: Path, monkeypatch) -> None:
    run4 = _load_run4()
    sentinel = object()

    def _make_mod(name: str) -> types.ModuleType:
        m = types.ModuleType(name)
        m.masked_mean_pool = sentinel  # type: ignore[attr-defined]
        m.make_lean4_hard_negative_proof = lambda item, pool, rng: ":= by trivial"  # type: ignore[attr-defined]
        return m

    r8_ctrl = _make_mod("run_jepa_leanlm_run8_overnight_limits_t4")
    r7 = _make_mod("run_jepa_leanlm_run7_t4")
    r6 = _make_mod("run_jepa_leanlm_overnight_run6_t4")
    r5 = _make_mod("run_jepa_leanlm_scaleup_run5_t4")
    monkeypatch.setitem(sys.modules, "run_jepa_leanlm_run7_t4", r7)
    monkeypatch.setitem(sys.modules, "run_jepa_leanlm_overnight_run6_t4", r6)
    monkeypatch.setitem(sys.modules, "run_jepa_leanlm_scaleup_run5_t4", r5)

    # Control arm with pool_mode="mean" leaves masked_mean_pool untouched
    info_ctrl = run4.patch_run8_order_sensitive(
        r8_ctrl, arm="control", pool_mode="mean", trap_neg_ratio=0.0, out_dir=tmp_path
    )
    assert info_ctrl["patched_pool_modules"] == []
    assert r8_ctrl.masked_mean_pool is sentinel
    assert r6.masked_mean_pool is sentinel

    # Treatment arm with mean_last_hybrid patches r8, r7, r6, and r5 with the same order-sensitive adapter
    r8_trt = _make_mod("run_jepa_leanlm_run8_overnight_limits_t4")
    info_trt = run4.patch_run8_order_sensitive(
        r8_trt, arm="treatment", pool_mode="mean_last_hybrid", trap_neg_ratio=0.5, out_dir=tmp_path
    )
    assert set(info_trt["patched_pool_modules"]) == {
        "run_jepa_leanlm_run8_overnight_limits_t4",
        "run_jepa_leanlm_run7_t4",
        "run_jepa_leanlm_overnight_run6_t4",
        "run_jepa_leanlm_scaleup_run5_t4",
    }
    assert r8_trt.masked_mean_pool is r6.masked_mean_pool
    assert r7.masked_mean_pool is r5.masked_mean_pool
    assert r6.masked_mean_pool is not sentinel

    # Reversal sensitivity verified through r6's patched pooler (which encode_mean_pool calls)
    h = np.array([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]], dtype=np.float32)
    m = np.ones((1, 3), dtype=np.float32)
    z_fwd = r6.masked_mean_pool(h, m)
    z_rev = r6.masked_mean_pool(h[:, ::-1, :].copy(), m)
    assert float(np.linalg.norm(z_fwd - z_rev)) > 0.1

    # Per-arm checkpoint directories are strictly distinct so control is never overwritten
    assert r8_ctrl.DEFAULT_DISK2_OUTPUT_DIR != r8_trt.DEFAULT_DISK2_OUTPUT_DIR
    assert Path(info_ctrl["arm_dir"]).is_dir() and Path(info_trt["arm_dir"]).is_dir()
    assert r8_ctrl.RUN8_PROGRESS_PATH.parent == r8_ctrl.DEFAULT_DISK2_OUTPUT_DIR
    assert r8_trt.RUN8_PROGRESS_PATH.parent == r8_trt.DEFAULT_DISK2_OUTPUT_DIR


def test_gwaya_rft_v2_forwards_backbone_to_dpo_driver(tmp_path: Path) -> None:
    r_rft = subprocess.run(
        [
            sys.executable, str(RFT_SCRIPT),
            "--tier", "gwenlaya-v4-4b",
            "--allow-exploratory-qwen35",
            "--output-dir", str(tmp_path / "rft_out"),
            "--dry-run",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r_rft.returncode == 0, r_rft.stderr
    rft_plan = json.loads(r_rft.stdout)
    cmd = rft_plan["train_cmd"]
    assert "--backbone" in cmd and cmd[cmd.index("--backbone") + 1] == "Qwen/Qwen3.5-4B"

    cands = tmp_path / "cands.jsonl"
    rows = []
    for i in range(4):
        rows.append({"id": f"c{i}_p", "cluster": f"c{i}", "label": 1, "prompt": f"p{i}", "code": f"def f{i}(x):\n    return x + {i + 1}\n"})
        rows.append({"id": f"c{i}_n", "cluster": f"c{i}", "label": 0, "prompt": f"p{i}", "code": f"def f{i}(x):\n    return x - {i + 1}\n"})
    cands.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    r_dpo = subprocess.run(
        [
            sys.executable, str(DPO_SCRIPT),
            "--domain", "python",
            "--candidates", str(cands),
            "--output-dir", str(tmp_path / "dpo_out"),
            "--scale", "3b",
            "--backbone", "Qwen/Qwen3.5-4B",
            "--dry-run",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r_dpo.returncode == 0, r_dpo.stderr
    assert json.loads(r_dpo.stdout)["backbone"] == "Qwen/Qwen3.5-4B"
