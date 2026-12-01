# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for Run 6F long-horizon NTP+InfoNCE+P0 control and L=256 high-res checkpoint audit (CPU-safe)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "run_jepa_leanlm_run6f_controls_t4.py"


def _load_run6f_module():
    spec = importlib.util.spec_from_file_location("run6f_controls", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run6f_controls"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_find_latest_wave_checkpoint_picks_highest_index(tmp_path: Path) -> None:
    mod = _load_run6f_module()
    assert mod.find_latest_wave_checkpoint(tmp_path) is None
    for idx in (1, 5, 12, 9):
        (tmp_path / f"jepa_leanlm_run6e_qwen25_15b_wave{idx:02d}.pt").write_bytes(b"ok")
    found = mod.find_latest_wave_checkpoint(tmp_path)
    assert found is not None
    assert found[0] == 12
    assert found[1].name == "jepa_leanlm_run6e_qwen25_15b_wave12.pt"


def test_load_lora_weights_into_modules_measures_exact_p0_annihilation(tmp_path: Path) -> None:
    mod = _load_run6f_module()
    from run_jepa_leanlm_scaleup_run5_t4 import ProjectedLoRALinear

    torch.manual_seed(11)
    d = 24
    base_lin = nn.Linear(d, d, bias=False)
    wrap = ProjectedLoRALinear(base_lin, r=4, alpha=8.0)
    q, _ = torch.linalg.qr(torch.randn(d, 8, dtype=torch.float64))
    v0 = q.T.contiguous().to(torch.float32)
    p0 = (torch.eye(d, dtype=torch.float64) - q @ q.T).to(torch.float32)
    wrap.P0 = p0
    with torch.no_grad():
        wrap.lora_B.normal_(0.0, 0.25)
    wrap.project_nullspace_()

    ckpt_path = tmp_path / "test_ckpt.pt"
    torch.save(
        {
            "step": 2400,
            "arm_name": "test_arm",
            "objective": "infonce",
            "use_p0": True,
            "lora_state_dict": {
                "layers.0.o_proj": {"lora_A": wrap.lora_A.detach().cpu(), "lora_B": wrap.lora_B.detach().cpu()}
            },
        },
        ckpt_path,
    )

    # Corrupt weights first, then verify reload restores exact null-space annihilation
    with torch.no_grad():
        wrap.lora_A.normal_(0.0, 1.0)
        wrap.lora_B.normal_(0.0, 1.0)
    annih_loaded, meta = mod.load_lora_weights_into_modules(
        {"layers.0.o_proj": wrap}, ckpt_path, {"layers.0.o_proj": v0}
    )
    assert meta["step"] == 2400
    assert wrap.active is True
    assert annih_loaded < 1e-5

    annih_base, base_meta = mod.load_lora_weights_into_modules(
        {"layers.0.o_proj": wrap}, None, {"layers.0.o_proj": v0}
    )
    assert annih_base == 0.0
    assert base_meta["checkpoint_path"] is None
    assert wrap.active is False
