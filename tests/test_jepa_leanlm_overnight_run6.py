# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for Run 6 overnight multi-corpus & multi-scale JEPA-LeanLM trainer (CPU-safe)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import random
import sys
import types

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "run_jepa_leanlm_overnight_run6_t4.py"


def _load_run6_module():
    spec = importlib.util.spec_from_file_location("run6_overnight", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run6_overnight"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_strip_code_fence_handles_python_cpp_and_plain() -> None:
    mod = _load_run6_module()
    assert mod._strip_code_fence("```python\ndef f(x):\n    return x + 1\n```") == "def f(x):\n    return x + 1"
    assert mod._strip_code_fence("```c++\nint main() { return 0; }\n```") == "int main() { return 0; }"
    assert mod._strip_code_fence("x = 42") == "x = 42"


def test_stratified_domain_pools_and_sattolo_derangement() -> None:
    mod = _load_run6_module()
    recs = []
    for dom in mod.ALL_DOMAINS:
        for i in range(6):
            recs.append({"view_a": f"{dom}_a_{i}", "view_b": f"{dom}_b_{i}", "domain": dom})

    doms, probs, pools = mod.build_stratified_domain_pools(recs, sattolo_derange=False, seed=42)
    assert set(doms) == set(mod.ALL_DOMAINS)
    assert abs(sum(probs) - 1.0) < 1e-9
    # Verify Lean 4 (mathlib + frontier) holds 50% sampling probability
    lean_prob = sum(p for d, p in zip(doms, probs) if d.startswith("lean4_"))
    assert abs(lean_prob - 0.50) < 1e-6

    # Verify sampling produces all domains
    rng = random.Random(123)
    batch = mod.sample_stratified_batch(rng, doms, probs, pools, batch_size=200)
    sampled_doms = {r["domain"] for r in batch}
    assert sampled_doms == set(mod.ALL_DOMAINS)

    # Verify Sattolo derangement produces zero fixed points within every domain
    _, _, der_pools = mod.build_stratified_domain_pools(recs, sattolo_derange=True, seed=99)
    for dom, items in der_pools.items():
        for i, item in enumerate(items):
            assert item["view_a"] == f"{dom}_a_{i}"
            assert item["view_b"] != f"{dom}_b_{i}"


def test_wrap_backbone_projected_lora_both_kinds_and_annihilation() -> None:
    mod = _load_run6_module()

    def _make_fake_model(d: int = 32, inter: int = 64, n_layers: int = 4) -> nn.Module:
        layers = nn.ModuleList()
        for _ in range(n_layers):
            blk = nn.Module()
            blk.self_attn = nn.Module()
            blk.self_attn.o_proj = nn.Linear(d, d, bias=False)
            blk.mlp = nn.Module()
            blk.mlp.gate_proj = nn.Linear(d, inter, bias=False)
            blk.mlp.up_proj = nn.Linear(d, inter, bias=False)
            blk.mlp.down_proj = nn.Linear(inter, d, bias=False)
            layers.append(blk)
        inner = nn.Module()
        inner.layers = layers
        m = nn.Module()
        m.model = inner
        return m

    # Test o_down wrapping (Qwen3-0.6B layout)
    m_od = _make_fake_model()
    mods_od = mod.wrap_backbone_projected_lora(m_od, adapt_layers=(2, 3), target_kind="o_down", lora_rank=4, lora_alpha=8.0)
    assert set(mods_od.keys()) == {"layers.2.o_proj", "layers.2.down_proj", "layers.3.o_proj", "layers.3.down_proj"}

    # Test o_gate_up wrapping (Qwen2.5-1.5B layout: all in_features == hidden_size == 32)
    m_ogu = _make_fake_model(d=32, inter=64)
    mods_ogu = mod.wrap_backbone_projected_lora(
        m_ogu, adapt_layers=(2, 3), target_kind="o_gate_up", lora_rank=4, lora_alpha=8.0
    )
    assert len(mods_ogu) == 6
    assert all(wrap.in_features == 32 for wrap in mods_ogu.values())

    # Verify exact P_0 annihilation on gate_proj & up_proj sharing the same calibration subspace V_0
    torch.manual_seed(7)
    q, _ = torch.linalg.qr(torch.randn(32, 12, dtype=torch.float64))
    v0 = q.T.contiguous()
    p0 = (torch.eye(32, dtype=torch.float64) - v0.T @ v0).to(torch.float32)
    for wrap in mods_ogu.values():
        with torch.no_grad():
            wrap.lora_B.normal_(0.0, 0.2)
        wrap.P0 = p0
        wrap.project_nullspace_()
        avt = wrap.lora_A.data @ v0.to(torch.float32).T
        frob = float(torch.linalg.norm((wrap.scale * wrap.lora_B.data) @ avt).item())
        assert frob < 1e-5


def test_save_progress_atomic_roundtrip(tmp_path: Path) -> None:
    mod = _load_run6_module()
    p = tmp_path / "run6_progress.json"
    mod.save_progress_atomic(p, {"total_deduplicated_pairs": 88000, "completed_arms": {"arm1": {"steps": 300}}})
    assert p.is_file()
    assert not p.with_suffix(".json.tmp").exists()
    text = p.read_text(encoding="utf-8")
    assert "88000" in text and "updated_utc" in text


def test_public_clean_filter_strictly_blocks_private_commercial_sources() -> None:
    mod = _load_run6_module()
    assert mod.is_run6_public_clean("mathlib4_algebra_001", "mathlib4_algebra", "theorem foo : True", "by trivial")
    assert not mod.is_run6_public_clean("id1", "user_veridials_rust_sundials", "theorem x : True", "by trivial")
    assert not mod.is_run6_public_clean("id2", "user_optimal_universality_triangular", "theorem x : True", "by trivial")
    assert not mod.is_run6_public_clean("id3", "clean_src", "optimal energy solver", "by trivial")
