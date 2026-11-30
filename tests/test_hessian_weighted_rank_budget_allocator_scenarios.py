# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Scenario tests for NEURAL-CTRL-DYN-54: Adaptive Per-Layer D4 Hessian-Weighted SVD Rank & <1% OFC Bit-Budget Allocator (PILOT18)."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from hivemind.security.owner_order_guardrail import (
    RequestIntentCategory,
    classify_request_intent,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner
from hivemind.swarm.folded_norm_ece_calibrator import ANSE_MAXIMUM_PAIN
from hivemind.swarm.hessian_weighted_rank_budget_allocator import (
    ALLOCATOR_RECEIPT_OBJECT,
    ALLOCATOR_SCHEMA,
    HessianRankBudgetConfig,
    allocate_adaptive_layer_rank_and_ofc_budget,
    compute_layer_storage_bytes,
    diagnose_hessian_vs_unweighted_svd_gain,
    diagnose_ofc_vs_random_fp16_channel_gain,
    execute_verified_budgeted_hessian_recovery,
    fit_hessian_weighted_svd_residual,
    quantize_weight_nf4_canonical,
    verify_budgeted_hessian_recovery_receipt,
)
from hivemind.swarm.logit_calibration_temperature_surgeon import compute_module_state_sha256

try:
    from gwaya.ast_audit import ZeroStubAudit
except ImportError:  # pragma: no cover - optional in lightweight CI runners
    ZeroStubAudit = None  # type: ignore[assignment,misc]


class _FallbackStubResult:
    """CI-safe stub audit result when optional ``gwaya`` is absent."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = tuple(violations)
        self.is_clean = len(violations) == 0
        self.penalty_energy = 0.0 if self.is_clean else 1e6


class _FallbackZeroStubAudit:
    """CI-safe fallback implementing both ``check_file`` and ``audit_python_code``."""

    def check_file(self, path: str | Path) -> list[str]:
        text = Path(path).read_text(encoding="utf-8")
        return list(self.audit_python_code(text).violations)

    def audit_python_code(self, code: str) -> _FallbackStubResult:
        tree = ast.parse(code)
        violations: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stmts = [
                    s
                    for s in node.body
                    if not (
                        isinstance(s, ast.Expr)
                        and isinstance(s.value, ast.Constant)
                        and isinstance(s.value.value, str)
                    )
                ]
                if not stmts or (len(stmts) == 1 and isinstance(stmts[0], ast.Pass)):
                    violations.append(f"stub function: {node.name}")
                if (
                    len(stmts) == 1
                    and isinstance(stmts[0], ast.Raise)
                    and isinstance(stmts[0].exc, ast.Call)
                    and isinstance(stmts[0].exc.func, ast.Name)
                    and stmts[0].exc.func.id == "NotImplementedError"
                ):
                    violations.append(f"NotImplementedError in {node.name}")
        return _FallbackStubResult(violations)


REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_MODULE_PATH = (
    REPO_ROOT / "src" / "hivemind" / "swarm" / "hessian_weighted_rank_budget_allocator.py"
)
TEST_FILE_PATH = Path(__file__).resolve()
ROADMAP_DOC_PATH = REPO_ROOT / "docs" / "NEURO_CONTROLLER_ROADMAP.md"
PLAN_DOC_PATH = REPO_ROOT / "docs" / "NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md"
EXPECTED_AGPL_HEADER = (
    "# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0."
)


@pytest.fixture(autouse=True, scope="module")
def _single_thread_cpu_torch() -> Any:
    """Eliminate OpenMP thread-pool spin on small deterministic CPU tensors."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev_threads)


def _load_module_from_path(name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _BudgetRecoveryCausalLM(nn.Module):
    """Deterministic multi-layer CPU causal LM with anisotropic activations and OFC channel."""

    def __init__(
        self,
        *,
        hidden_size: int = 256,
        vocab_size: int = 32,
        seed: int = 20265410,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        gen = torch.Generator(device="cpu").manual_seed(seed)

        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj_early = nn.Linear(hidden_size, hidden_size, bias=False)
        self.proj_mid = nn.Linear(hidden_size, hidden_size, bias=False)
        self.proj_late = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        with torch.no_grad():
            self.embed.weight.zero_()
            # 4 domain token families (0..7 D0_prose, 8..15 D1_code, 16..23 D2_math, 24..31 D3_physics)
            # Strong anisotropic activation channels (massive outliers at cols 0, 1 + structured domain blocks)
            for d_idx in range(4):
                t_lo = 8 * d_idx
                c_lo = 16 * d_idx
                pat = torch.randn((8, 16), generator=gen) * 1.4
                self.embed.weight[t_lo : t_lo + 8, c_lo : c_lo + 16] = pat
                # Strong shared high-Hessian channels 0..1
                self.embed.weight[t_lo : t_lo + 8, 0] = 14.0 * (1.0 if d_idx % 2 == 0 else -1.0)
                self.embed.weight[t_lo : t_lo + 8, 1] = 11.0 * (0.5 + 0.3 * d_idx)
                self.embed.weight[t_lo : t_lo + 8, 64:] = 0.06 * torch.randn((8, hidden_size - 64), generator=gen)

            # Heterogeneous layers: proj_early & proj_late carry high-amplitude NF4-sensitive outlier weights;
            # proj_mid is smooth/low-amplitude (benefits little from high SVD rank).
            w_e = 0.25 * torch.randn((hidden_size, hidden_size), generator=gen)
            w_e[:, 0:4] *= 3.8
            w_e[:, 64:] *= 0.04
            self.proj_early.weight.copy_(w_e)

            self.proj_mid.weight.copy_(0.04 * torch.randn((hidden_size, hidden_size), generator=gen))

            w_l = 0.30 * torch.randn((hidden_size, hidden_size), generator=gen)
            w_l[:, 0:8] *= 3.2
            w_l[:, 64:] *= 0.04
            self.proj_late.weight.copy_(w_l)

            # Construct lm_head to align strongly with post-projection states of next-token targets
            self.lm_head.weight.zero_()
            for tok in range(vocab_size):
                nxt = (tok // 8) * 8 + ((tok + 1) % 8)
                h0 = self.embed.weight[tok : tok + 1]
                h1 = h0 + 0.35 * F.linear(h0, self.proj_early.weight)
                h2 = h1 + 0.15 * F.linear(h1, self.proj_mid.weight)
                h3 = h2 + 0.35 * F.linear(h2, self.proj_late.weight)
                u = self.norm(h3).squeeze(0)
                self.lm_head.weight[nxt] += 2.6 * u / u.norm().clamp_min(1e-6)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        h = h + 0.35 * self.proj_early(h)
        h = h + 0.15 * self.proj_mid(h)
        h = h + 0.35 * self.proj_late(h)
        return self.lm_head(self.norm(h))


def _make_domain_chunks(*, n_per_domain: int = 4, seq_len: int = 10, seed: int = 20265420) -> list[dict[str, Any]]:
    """Build deterministic cyclic next-token sequences across D0_prose + 3 specialist domains."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    domain_names = ("D0_prose", "D1_code", "D2_math", "D3_physics")
    chunks: list[dict[str, Any]] = []
    for d_idx, dom in enumerate(domain_names):
        base = 8 * d_idx
        for c_idx in range(n_per_domain):
            start = (c_idx * 2 + int(torch.randint(0, 8, (1,), generator=gen).item())) % 8
            ids = [base + ((start + t) % 8) for t in range(seq_len)]
            chunks.append({"domain": dom, "ids": ids})
    return chunks


# ---------------------------------------------------------------------------
# Scenario 1: Exact Hessian-Weighted vs Unweighted SVD Dominance at Matched BPP
# ---------------------------------------------------------------------------


def test_scenario_1_hessian_vs_unweighted_svd_strict_dominance_matched_bpp() -> None:
    """PILOT18 H18-B: D4 Hessian SVD strictly dominates byte-matched Unweighted SVD."""
    gen = torch.Generator(device="cpu").manual_seed(20265401)
    d_out, d_in = 96, 96
    # Construct weights with massive low-Hessian variance in cols 16..95 and subtle high-Hessian structure in cols 0..15
    w_fp32 = torch.randn((d_out, d_in), generator=gen, dtype=torch.float32)
    w_fp32[:, :16] *= 0.25
    w_fp32[:, 16:] *= 2.5
    w_nf4 = quantize_weight_nf4_canonical(w_fp32, block_size=64)

    diag_h = torch.full((d_in,), 1e-2, dtype=torch.float32)
    diag_h[:16] = torch.linspace(400.0, 120.0, 16)

    diag = diagnose_hessian_vs_unweighted_svd_gain(w_fp32, w_nf4, diag_h, rank=16, eps=1e-6)
    assert diag["byte_cost_matched"] is True
    assert diag["unweighted_svd_fp16_bytes"] == diag["hessian_svd_fp16_bytes"]
    assert diag["unweighted_svd_fp16_bytes"] == 2 * 16 * (d_out + d_in)
    assert diag["hessian_dominates_unweighted"] is True
    assert diag["strict_hessian_dominance"] is True
    assert diag["hessian_recovery_frac"] > 0.90
    assert diag["unweighted_recovery_frac"] < 0.40
    assert diag["hessian_gain_ratio"] > 0.50
    assert diag["unweighted_to_hessian_err_ratio"] > 5.0
    assert diag["bits_per_param"] > diag["base_nf4_bpp"]

    # Independent cross-check of exact ||(E_q - R) H^{1/2}||_F^2 from fit_hessian_weighted_svd_residual
    w_rec, b_mat, a_mat, fit_meta = fit_hessian_weighted_svd_residual(
        w_fp32, w_nf4, diag_h, rank=16, eps=1e-6
    )
    assert b_mat.shape == (d_out, 16)
    assert a_mat.shape == (16, d_in)
    h_reg = diag_h.to(torch.float64) + 1e-6
    exact_err = float((((w_fp32.to(torch.float64) - w_rec.to(torch.float64)).pow(2)) * h_reg.unsqueeze(0)).sum().item())
    assert exact_err == pytest.approx(diag["hessian_svd_hessian_err_sq"], rel=1e-5, abs=1e-6)
    assert fit_meta["final_hessian_err_sq"] == pytest.approx(diag["hessian_svd_hessian_err_sq"], rel=1e-9)

    # Extreme anisotropic H18-B contrast: unweighted SVD spends rank-1 on low-H col (~0% recovery) vs >98% for D4
    e_corr = torch.zeros((4, 4), dtype=torch.float64)
    e_corr[:, 0] = torch.tensor([10.0, 10.0, 0.0, 0.0], dtype=torch.float64)
    e_corr[:, 1] = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float64)
    h_aniso = torch.tensor([1.0, 10000.0, 1.0, 1.0], dtype=torch.float64)
    aniso_diag = diagnose_hessian_vs_unweighted_svd_gain(e_corr, torch.zeros_like(e_corr), h_aniso, rank=1, eps=1e-6)
    assert aniso_diag["unweighted_recovery_frac"] < 0.02
    assert aniso_diag["hessian_recovery_frac"] > 0.98
    assert aniso_diag["hessian_gain_ratio"] > 0.96
    assert aniso_diag["unweighted_to_hessian_err_ratio"] > 50.0
    assert aniso_diag["strict_hessian_dominance"] is True

    # Rank-0 boundary
    z_diag = diagnose_hessian_vs_unweighted_svd_gain(w_fp32, w_nf4, diag_h, rank=0, eps=1e-6)
    assert z_diag["effective_rank"] == 0
    assert z_diag["unweighted_svd_hessian_err_sq"] == pytest.approx(z_diag["base_hessian_err_sq"])
    assert z_diag["hessian_svd_hessian_err_sq"] == pytest.approx(z_diag["base_hessian_err_sq"])
    w_rec0, b0, a0, m0 = fit_hessian_weighted_svd_residual(w_fp32, w_nf4, diag_h, rank=0, eps=1e-6)
    assert b0.shape == (d_out, 0) and a0.shape == (0, d_in) and m0["effective_rank"] == 0
    assert torch.equal(w_rec0, w_nf4)


# ---------------------------------------------------------------------------
# Scenario 2: Adaptive Budget Conservation Across Heterogeneous 196-Layer Model
# ---------------------------------------------------------------------------


def test_scenario_2_adaptive_budget_conservation_heterogeneous_196_layers() -> None:
    """PILOT18 3x-scale (196 layers): strictly <= max_avg_bpp (<=0.30x FP16) & outperforms uniform rank."""
    gen = torch.Generator(device="cpu").manual_seed(20265402)
    # 28 transformer layers x 7 projections = 196 Qwen2.5-1.5B-shaped heterogeneous linear projections
    proj_shapes = (
        ("q_proj", 1536, 1536),
        ("k_proj", 256, 1536),
        ("v_proj", 256, 1536),
        ("o_proj", 1536, 1536),
        ("gate_proj", 8960, 1536),
        ("up_proj", 8960, 1536),
        ("down_proj", 1536, 8960),
    )
    specs_196: list[dict[str, Any]] = []
    for layer_idx in range(28):
        # Early (0..3) and late (24..27) layers have high Hessian curvature; middle layers are flatter
        is_sensitive = layer_idx < 4 or layer_idx >= 24
        for pname, d_out, d_in in proj_shapes:
            scale = 12.0 if (is_sensitive and pname in ("o_proj", "down_proj", "q_proj")) else (
                3.5 if is_sensitive else 0.35
            )
            sv = torch.linspace(scale, scale * 0.15, 32, dtype=torch.float64) * (
                0.9 + 0.2 * torch.rand(32, generator=gen, dtype=torch.float64)
            )
            base_err = float(sv.pow(2).sum().item() * 1.15)
            ofc_gains = [base_err * 0.025 for _ in range(12)] if is_sensitive else [base_err * 0.0005 for _ in range(4)]
            specs_196.append(
                {
                    "name": f"model.layers.{layer_idx}.{pname}",
                    "d_out": d_out,
                    "d_in": d_in,
                    "base_hessian_err_sq": base_err,
                    "singular_values": sv,
                    "ofc_col_err_reductions": ofc_gains,
                }
            )

    assert len(specs_196) == 196
    plan_a = allocate_adaptive_layer_rank_and_ofc_budget(
        specs_196, max_avg_bpp=4.80, candidate_ranks=(0, 8, 16, 32), ofc_channel_cap_frac=0.01
    )
    plan_b = allocate_adaptive_layer_rank_and_ofc_budget(
        specs_196, max_avg_bpp=4.80, candidate_ranks=(0, 8, 16, 32), ofc_channel_cap_frac=0.01
    )
    assert plan_a == plan_b  # 100% deterministic
    assert plan_a["num_layers"] == 196
    assert plan_a["budget_within_limit"] is True
    assert plan_a["global_avg_bpp"] <= 4.80
    assert plan_a["fp16_size_ratio"] <= 0.30
    assert plan_a["ofc_cap_within_limit"] is True
    assert plan_a["max_layer_ofc_frac"] <= 0.01 + 1e-12
    assert plan_a["total_ofc_channels_allocated"] > 0
    assert plan_a["total_hessian_recovery_frac"] > 0.65
    assert plan_a["adaptive_vs_uniform_gain_ratio"] > 0.02

    # Tighter 4.48 bpp budget also strictly conserved and differentiates high vs low sensitivity layers
    plan_tight = allocate_adaptive_layer_rank_and_ofc_budget(
        specs_196, max_avg_bpp=4.48, candidate_ranks=(0, 8, 16, 32), ofc_channel_cap_frac=0.01
    )
    assert plan_tight["budget_within_limit"] is True
    assert plan_tight["global_avg_bpp"] <= 4.48
    by_name = {r["name"]: r for r in plan_tight["layer_allocations"]}
    assert by_name["model.layers.0.o_proj"]["selected_rank"] >= by_name["model.layers.14.gate_proj"]["selected_rank"]
    assert plan_tight["adaptive_vs_uniform_gain_ratio"] > 0.05

    # Tensor-mode heterogeneous allocation (both with and without precomputed weight_nf4)
    w_high = 2.0 * torch.randn((64, 100), generator=gen)
    h_high = torch.full((100,), 1.0)
    h_high[:8] = 500.0
    w_low = 0.05 * torch.randn((64, 100), generator=gen)
    h_low = torch.full((100,), 0.1)
    t_plan = allocate_adaptive_layer_rank_and_ofc_budget(
        [
            {"name": "high_sens", "weight_fp32": w_high, "diag_hessian": h_high, "ofc_channel_indices": [0]},
            {
                "name": "low_sens",
                "weight_fp32": w_low,
                "weight_nf4": quantize_weight_nf4_canonical(w_low, block_size=64),
                "diag_hessian": h_low,
            },
        ],
        max_avg_bpp=4.75,
        candidate_ranks=(0, 2, 4, 8),
        ofc_channel_cap_frac=0.01,
    )
    assert t_plan["budget_within_limit"] is True
    assert t_plan["global_avg_bpp"] <= 4.75
    t_by = {r["name"]: r for r in t_plan["layer_allocations"]}
    assert t_by["high_sens"]["selected_rank"] > t_by["low_sens"]["selected_rank"]
    assert t_by["high_sens"]["selected_ofc_frac"] <= 0.01


# ---------------------------------------------------------------------------
# Scenario 3: <1% OFC+Outlier FP16 vs Random-1% FP16 Advantage (H18-A) & ARM5 Synergy
# ---------------------------------------------------------------------------


def test_scenario_3_ofc_sub1pct_vs_random_1pct_fp16_advantage() -> None:
    """PILOT18 H18-A: <1% OFC+Outlier FP16 dominates byte-matched Random-1% FP16; combines super-additively with D4."""
    gen = torch.Generator(device="cpu").manual_seed(20265403)
    d_out, d_in = 64, 200
    w_fp32 = 0.4 * torch.randn((d_out, d_in), generator=gen, dtype=torch.float32)
    w_fp32[:, 7] *= 5.0
    w_fp32[:, 142] *= 4.5
    w_nf4 = quantize_weight_nf4_canonical(w_fp32, block_size=64)

    diag_h = torch.ones(d_in, dtype=torch.float32)
    diag_h[7] = 500.0
    diag_h[142] = 450.0
    diag_h[20:28] = 15.0

    ofc_diag = diagnose_ofc_vs_random_fp16_channel_gain(
        w_fp32,
        w_nf4,
        diag_h,
        ofc_channel_indices=torch.tensor([7], dtype=torch.long),
        ofc_channel_cap_frac=0.01,
        eps=1e-6,
        num_random_trials=12,
        seed=20265403,
    )
    assert ofc_diag["byte_cost_matched"] is True
    assert ofc_diag["selected_ofc_count"] == 2  # 2/200 == 1.0% <= 0.01
    assert ofc_diag["selected_ofc_frac"] <= 0.01
    assert set(ofc_diag["selected_ofc_indices"]) == {7, 142}
    assert ofc_diag["ofc_dominates_random"] is True
    assert ofc_diag["ofc_recovery_frac"] > 0.20
    assert ofc_diag["random_mean_recovery_frac"] < 0.06
    assert ofc_diag["ofc_vs_random_err_reduction_ratio"] > 5.0

    # Zero-cap edge case
    zero_cap = diagnose_ofc_vs_random_fp16_channel_gain(
        w_fp32, w_nf4, diag_h, ofc_channel_cap_frac=0.0, num_random_trials=2
    )
    assert zero_cap["selected_ofc_count"] == 0
    assert zero_cap["ofc_dominates_random"] is False

    # PILOT18 ARM5 synergy: OFC+Outlier <1% FP16 + D4 Hessian SVD Rank-8 beats both alone
    _, _, _, only_d4 = fit_hessian_weighted_svd_residual(w_fp32, w_nf4, diag_h, rank=8, eps=1e-6)
    _, _, _, both_arm5 = fit_hessian_weighted_svd_residual(
        w_fp32, w_nf4, diag_h, rank=8, eps=1e-6, ofc_channel_indices=ofc_diag["selected_ofc_indices"]
    )
    assert both_arm5["final_hessian_err_sq"] < only_d4["final_hessian_err_sq"]
    assert both_arm5["final_hessian_err_sq"] < ofc_diag["ofc_hessian_err_sq"]
    assert both_arm5["hessian_recovery_frac"] > only_d4["hessian_recovery_frac"]


# ---------------------------------------------------------------------------
# Scenario 4: Verified End-to-End Budgeted Recovery, ANSE Delta E < 0, D0 Guard & 0.0 Rollback
# ---------------------------------------------------------------------------


def test_scenario_4_verified_budgeted_recovery_anse_gate_and_atomic_rollback() -> None:
    """PILOT18 ARM5 end-to-end: commits under ANSE Delta E < 0 & D0 <= +1.0%; 0.0 bitwise rollback on breach."""
    base_fp32_model = _BudgetRecoveryCausalLM(hidden_size=128, vocab_size=32, seed=20265410)
    cal_chunks = _make_domain_chunks(n_per_domain=3, seq_len=8, seed=20265420)
    eval_chunks = _make_domain_chunks(n_per_domain=3, seq_len=8, seed=20265421)

    target_layers = ("proj_early", "proj_mid", "proj_late")
    fp32_refs = {name: getattr(base_fp32_model, name).weight.detach().clone() for name in target_layers}

    # Build NF4 parent model
    nf4_parent = copy.deepcopy(base_fp32_model)
    with torch.no_grad():
        for name in target_layers:
            mod = getattr(nf4_parent, name)
            mod.weight.copy_(quantize_weight_nf4_canonical(mod.weight, block_size=64))
    parent_sha = compute_module_state_sha256(nf4_parent)

    # 4A: Verified PASS commit starting from NF4 parent + FP32 reference weights
    cfg = HessianRankBudgetConfig(
        max_avg_bpp=4.80,
        candidate_ranks=(0, 2, 4, 8),
        ofc_channel_cap_frac=0.01,
        max_general_drift_rel=0.01,
        max_domain_drift_rel=0.01,
    )
    recovered_model, receipt = execute_verified_budgeted_hessian_recovery(
        nf4_parent,
        eval_chunks,
        fp32_reference_weights=fp32_refs,
        target_layer_names=target_layers,
        calibration_chunks=cal_chunks,
        config=cfg,
    )
    assert receipt["accepted"] is True
    assert receipt["rolled_back"] is False
    assert receipt["rejection_reasons"] == []
    assert receipt["rollback_max_abs_diff"] == 0.0
    assert receipt["bits_per_param"] <= 4.80
    assert receipt["fp16_size_ratio"] <= 0.30
    assert receipt["anse_delta_e"] < 0.0
    assert receipt["delta_nll_vs_nf4"] < 0.0
    assert receipt["nll_recovery_frac"] > 0.25
    assert receipt["general_drift_ratio"] <= 0.01
    assert receipt["worst_domain_drift_ratio"] <= 0.01
    assert receipt["all_layers_hessian_dominate_unweighted"] is True
    assert receipt["hessian_gain_ratio"] > 0.0
    assert receipt["parent_state_sha256"] == parent_sha
    assert receipt["final_state_sha256"] == compute_module_state_sha256(recovered_model)
    assert receipt["final_state_sha256"] != parent_sha
    assert verify_budgeted_hessian_recovery_receipt(receipt) is True
    # Original nf4_parent was untouched (inplace=False)
    assert compute_module_state_sha256(nf4_parent) == parent_sha

    # 4B: Auto-NF4 path (fp32_reference_weights=None, inplace=True, explicit diag_hessians & ofc_channels_by_layer)
    auto_model = copy.deepcopy(base_fp32_model)
    auto_model.train()  # verify training flag is restored in finally
    auto_cfg = HessianRankBudgetConfig(max_avg_bpp=4.80, candidate_ranks=(0, 2, 4), inplace=True)
    h_explicit = torch.ones(128, dtype=torch.float32)
    h_explicit[:4] = 200.0
    out_auto, rec_auto = execute_verified_budgeted_hessian_recovery(
        auto_model,
        eval_chunks,
        diag_hessians={"proj_early": h_explicit},
        ofc_channels_by_layer={"proj_early": [0]},
        config=auto_cfg,
    )
    assert out_auto is auto_model
    assert auto_model.training is True
    assert rec_auto["accepted"] is True
    assert rec_auto["anse_delta_e"] < 0.0
    assert rec_auto["bits_per_param"] <= 4.80
    assert verify_budgeted_hessian_recovery_receipt(rec_auto) is True

    # 4C: D0 > +1.0% violation triggers ANSE_MAXIMUM_PAIN and EXACT 0.0 atomic bitwise rollback
    hostile_override = {"proj_early": -3.0 * fp32_refs["proj_early"], "proj_late": -3.0 * fp32_refs["proj_late"]}
    rolled_model, rec_fail = execute_verified_budgeted_hessian_recovery(
        nf4_parent,
        eval_chunks,
        fp32_reference_weights=fp32_refs,
        target_layer_names=target_layers,
        config=cfg,
        candidate_weight_override=hostile_override,
    )
    assert rec_fail["accepted"] is False
    assert rec_fail["rolled_back"] is True
    assert rec_fail["anse_energy"] == ANSE_MAXIMUM_PAIN
    assert rec_fail["rollback_max_abs_diff"] == 0.0
    assert "general_d0_drift_exceeded" in rec_fail["rejection_reasons"]
    assert "worst_domain_drift_exceeded" in rec_fail["rejection_reasons"]
    assert "anse_energy_not_improved" in rec_fail["rejection_reasons"]
    assert rec_fail["final_state_sha256"] == parent_sha
    assert compute_module_state_sha256(rolled_model) == parent_sha
    for k, v in nf4_parent.state_dict().items():
        assert torch.equal(rolled_model.state_dict()[k], v)
    assert verify_budgeted_hessian_recovery_receipt(rec_fail) is True

    # 4D: Zero-improvement candidate (rank=0, ofc=0) rejected by strict ANSE Delta E < 0 with 0.0 rollback
    noop_cfg = HessianRankBudgetConfig(
        max_avg_bpp=4.80, candidate_ranks=(0,), ofc_channel_cap_frac=0.0, require_strict_energy_drop=True
    )
    noop_model, rec_noop = execute_verified_budgeted_hessian_recovery(
        nf4_parent,
        eval_chunks,
        fp32_reference_weights=fp32_refs,
        target_layer_names=target_layers,
        config=noop_cfg,
    )
    assert rec_noop["accepted"] is False
    assert rec_noop["rolled_back"] is True
    assert rec_noop["rollback_max_abs_diff"] == 0.0
    assert rec_noop["final_state_sha256"] == parent_sha
    assert rec_noop["rejection_reasons"] == ["anse_energy_not_improved"]
    assert compute_module_state_sha256(noop_model) == parent_sha


# ---------------------------------------------------------------------------
# Scenario 5: Canonical SHA-256 Receipt Tamper Rejection & Edge Validation
# ---------------------------------------------------------------------------


def test_scenario_5_canonical_sha256_receipt_tamper_rejection_and_validation() -> None:
    """Rejects any SHA-256 receipt tampering and validates all input/boundary error contracts."""
    model = _BudgetRecoveryCausalLM(hidden_size=64, vocab_size=32, seed=20265411)
    chunks = _make_domain_chunks(n_per_domain=2, seq_len=6, seed=20265422)
    chunks_with_tensor = [
        {"domain": ch["domain"], "ids": torch.tensor(ch["ids"], dtype=torch.long) if i == 0 else ch["ids"]}
        for i, ch in enumerate(chunks)
    ]
    fast_cfg = HessianRankBudgetConfig(max_avg_bpp=4.80, candidate_ranks=(0, 1))
    _, receipt = execute_verified_budgeted_hessian_recovery(
        model,
        chunks_with_tensor,
        target_layer_names=("proj_early",),
        config=fast_cfg,
    )
    assert verify_budgeted_hessian_recovery_receipt(receipt) is True

    # Tamper every critical field and confirm deterministic rejection
    for key, bad_val in (
        ("bits_per_param", 4.10),
        ("anse_delta_e", -9.99),
        ("general_drift_ratio", -0.50),
        ("accepted", not receipt["accepted"]),
        ("final_state_sha256", "0" * 64),
        ("schema", "tampered/1"),
        ("object", "tampered.obj"),
        ("receipt_sha256", "not-a-sha256"),
    ):
        tampered = dict(receipt)
        tampered[key] = bad_val
        assert verify_budgeted_hessian_recovery_receipt(tampered) is False

    with pytest.raises(TypeError, match="Mapping"):
        verify_budgeted_hessian_recovery_receipt("bad")  # type: ignore[arg-type]
    assert (
        verify_budgeted_hessian_recovery_receipt(
            {
                "object": ALLOCATOR_RECEIPT_OBJECT,
                "schema": ALLOCATOR_SCHEMA,
                "receipt_sha256": "0" * 64,
                "bad": float("nan"),
            }
        )
        is False
    )

    # Validation coverage across config, storage, diagnostics, allocator, and recovery
    with pytest.raises(TypeError, match="bool"):
        HessianRankBudgetConfig(double_quant_scales="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="int"):
        HessianRankBudgetConfig(nf4_block_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 8"):
        HessianRankBudgetConfig(nf4_block_size=4)
    with pytest.raises(TypeError, match="real number"):
        HessianRankBudgetConfig(max_avg_bpp="4.8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        HessianRankBudgetConfig(max_avg_bpp=float("nan"))
    with pytest.raises(ValueError, match="> 0.0"):
        HessianRankBudgetConfig(hessian_eps=0.0)
    with pytest.raises(ValueError, match=">= 4.05"):
        HessianRankBudgetConfig(max_avg_bpp=3.5)
    with pytest.raises(ValueError, match="<= 16.0"):
        HessianRankBudgetConfig(max_avg_bpp=18.0)
    with pytest.raises(TypeError, match="candidate_ranks"):
        HessianRankBudgetConfig(candidate_ranks="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        HessianRankBudgetConfig(candidate_ranks=())
    with pytest.raises(TypeError, match="ignore_index"):
        HessianRankBudgetConfig(ignore_index=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="general_prefixes"):
        HessianRankBudgetConfig(general_prefixes=())
    with pytest.raises(ValueError, match="general_prefixes"):
        HessianRankBudgetConfig(general_prefixes=("",))

    # compute_layer_storage_bytes double_quant=False & ofc overflow
    st_fp16_scales = compute_layer_storage_bytes(16, 16, rank=2, ofc_channel_count=1, double_quant_scales=False)
    assert st_fp16_scales["base_nf4_bpp"] > 4.20
    with pytest.raises(ValueError, match="cannot exceed d_in"):
        compute_layer_storage_bytes(16, 16, ofc_channel_count=17)

    # Tensor & Hessian validation
    w_ok = torch.ones((8, 8))
    h_ok = torch.ones(8)
    with pytest.raises(TypeError, match="torch.Tensor"):
        quantize_weight_nf4_canonical([[1.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="2D tensor"):
        quantize_weight_nf4_canonical(torch.ones(8))
    with pytest.raises(TypeError, match="floating-point"):
        quantize_weight_nf4_canonical(torch.ones((4, 4), dtype=torch.long))
    with pytest.raises(ValueError, match="finite"):
        quantize_weight_nf4_canonical(torch.tensor([[1.0, float("inf")], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="must match"):
        diagnose_hessian_vs_unweighted_svd_gain(w_ok, torch.ones((8, 4)), h_ok)
    with pytest.raises(TypeError, match="torch.Tensor"):
        diagnose_hessian_vs_unweighted_svd_gain(w_ok, w_ok, [1.0] * 8)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1D tensor"):
        diagnose_hessian_vs_unweighted_svd_gain(w_ok, w_ok, torch.ones((2, 4)))
    with pytest.raises(TypeError, match="floating-point"):
        diagnose_hessian_vs_unweighted_svd_gain(w_ok, w_ok, torch.ones(8, dtype=torch.long))
    with pytest.raises(ValueError, match="finite"):
        diagnose_hessian_vs_unweighted_svd_gain(w_ok, w_ok, torch.tensor([float("nan")] + [1.0] * 7))
    with pytest.raises(ValueError, match="non-negative"):
        diagnose_hessian_vs_unweighted_svd_gain(w_ok, w_ok, torch.tensor([-1.0] + [1.0] * 7))
    with pytest.raises(ValueError, match="must match"):
        fit_hessian_weighted_svd_residual(w_ok, torch.ones((4, 8)), h_ok)
    with pytest.raises(ValueError, match="must match"):
        diagnose_ofc_vs_random_fp16_channel_gain(w_ok, torch.ones((4, 8)), h_ok)
    with pytest.raises(ValueError, match="1D integer"):
        fit_hessian_weighted_svd_residual(w_ok, w_ok, h_ok, ofc_channel_indices=torch.ones((2, 2), dtype=torch.long))
    with pytest.raises(TypeError, match="sequence or 1D"):
        fit_hessian_weighted_svd_residual(w_ok, w_ok, h_ok, ofc_channel_indices="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="out of bounds"):
        fit_hessian_weighted_svd_residual(w_ok, w_ok, h_ok, ofc_channel_indices=[99])

    # Allocator validation & base-footprint infeasibility
    with pytest.raises(ValueError, match="non-empty sequence"):
        allocate_adaptive_layer_rank_and_ofc_budget([])
    with pytest.raises(TypeError, match="Mapping"):
        allocate_adaptive_layer_rank_and_ofc_budget(["bad"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="non-empty string 'name'"):
        allocate_adaptive_layer_rank_and_ofc_budget([{"name": ""}])
    with pytest.raises(ValueError, match="diag_hessian"):
        allocate_adaptive_layer_rank_and_ofc_budget([{"name": "l0", "weight_fp32": w_ok}])
    with pytest.raises(ValueError, match="must match"):
        allocate_adaptive_layer_rank_and_ofc_budget(
            [{"name": "l0", "weight_fp32": w_ok, "weight_nf4": torch.ones((4, 8)), "diag_hessian": h_ok}]
        )
    with pytest.raises(TypeError, match="singular_values"):
        allocate_adaptive_layer_rank_and_ofc_budget(
            [{"name": "l0", "d_out": 16, "d_in": 16, "base_hessian_err_sq": 1.0}]
        )
    with pytest.raises(ValueError, match="Duplicate layer name"):
        allocate_adaptive_layer_rank_and_ofc_budget(
            [
                {"name": "dup", "d_out": 64, "d_in": 64, "base_hessian_err_sq": 1.0, "singular_values": [1.0]},
                {"name": "dup", "d_out": 64, "d_in": 64, "base_hessian_err_sq": 1.0, "singular_values": [1.0]},
            ]
        )
    with pytest.raises(ValueError, match="below base NF4 footprint"):
        allocate_adaptive_layer_rank_and_ofc_budget(
            [{"name": "tiny", "d_out": 8, "d_in": 8, "base_hessian_err_sq": 1.0, "singular_values": [1.0]}],
            max_avg_bpp=4.06,
        )

    # Recovery pipeline validation branches
    with pytest.raises(TypeError, match="nn.Module"):
        execute_verified_budgeted_hessian_recovery("bad", chunks)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="HessianRankBudgetConfig"):
        execute_verified_budgeted_hessian_recovery(model, chunks, config="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty sequence"):
        execute_verified_budgeted_hessian_recovery(model, [])
    with pytest.raises(ValueError, match="'ids'"):
        execute_verified_budgeted_hessian_recovery(model, [{"domain": "D0_a"}])
    with pytest.raises(ValueError, match="'domain'"):
        execute_verified_budgeted_hessian_recovery(model, [{"ids": [0, 1]}])
    with pytest.raises(ValueError, match="1D integer"):
        execute_verified_budgeted_hessian_recovery(model, [{"domain": "D0_a", "ids": torch.ones(4)}])
    with pytest.raises(TypeError, match="sequence or 1D"):
        execute_verified_budgeted_hessian_recovery(model, [{"domain": "D0_a", "ids": "bad"}])
    with pytest.raises(ValueError, match="length >= 2"):
        execute_verified_budgeted_hessian_recovery(model, [{"domain": "D0_a", "ids": [0]}])
    with pytest.raises(ValueError, match="identical sequence lengths"):
        execute_verified_budgeted_hessian_recovery(
            model, [{"domain": "D0_a", "ids": [0, 1, 2]}, {"domain": "D1_b", "ids": [0, 1]}]
        )
    with pytest.raises(ValueError, match="too short"):
        execute_verified_budgeted_hessian_recovery(
            model, chunks, config=HessianRankBudgetConfig(score_from=20)
        )
    with pytest.raises(ValueError, match="both general and specialist"):
        execute_verified_budgeted_hessian_recovery(
            model, [{"domain": "D0_a", "ids": [0, 1, 2, 3]}, {"domain": "D0_b", "ids": [0, 1, 2, 3]}]
        )
    with pytest.raises(ValueError, match="at least one nn.Linear"):
        execute_verified_budgeted_hessian_recovery(nn.Identity(), chunks)
    with pytest.raises(ValueError, match="target_layer_names"):
        execute_verified_budgeted_hessian_recovery(model, chunks, target_layer_names=[])
    with pytest.raises(ValueError, match="not an nn.Linear"):
        execute_verified_budgeted_hessian_recovery(model, chunks, target_layer_names=["missing"])
    with pytest.raises(TypeError, match="Mapping"):
        execute_verified_budgeted_hessian_recovery(model, chunks, fp32_reference_weights="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing target layer"):
        execute_verified_budgeted_hessian_recovery(model, chunks, fp32_reference_weights={})
    with pytest.raises(ValueError, match="shape"):
        execute_verified_budgeted_hessian_recovery(
            model,
            chunks,
            target_layer_names=["proj_early"],
            fp32_reference_weights={"proj_early": torch.ones((4, 4))},
        )
    with pytest.raises(ValueError, match="shape"):
        execute_verified_budgeted_hessian_recovery(
            model,
            chunks,
            target_layer_names=["proj_early"],
            candidate_weight_override={"proj_early": torch.ones((4, 4))},
        )

    # Tuple / .logits / bad-output & non-finite logit guards
    class _TupleOutLM(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return (self.inner(x), None)

    class _ObjOutLM(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> Any:
            return type("_Out", (), {"logits": self.inner(x)})()

    class _BadOutLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.float()

    class _NaNOutLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((x.shape[0], x.shape[1], 32), float("nan"))

    _, r_tup = execute_verified_budgeted_hessian_recovery(
        _TupleOutLM(model), chunks[:4], target_layer_names=("inner.proj_early",), config=fast_cfg
    )
    assert verify_budgeted_hessian_recovery_receipt(r_tup) is True
    _, r_obj = execute_verified_budgeted_hessian_recovery(
        _ObjOutLM(model), chunks[:4], target_layer_names=("inner.proj_early",), config=fast_cfg
    )
    assert verify_budgeted_hessian_recovery_receipt(r_obj) is True
    with pytest.raises(ValueError, match="3D logit tensor"):
        execute_verified_budgeted_hessian_recovery(_BadOutLM(), chunks)
    with pytest.raises(ValueError, match="non-finite logits"):
        execute_verified_budgeted_hessian_recovery(_NaNOutLM(), chunks)


# ---------------------------------------------------------------------------
# Scenario 6: Security, AGPL-3.0, ZeroStubAudit, Lateral Movement, Guardrail & Docs
# ---------------------------------------------------------------------------


def test_scenario_6_security_agpl_zerostub_owner_guardrail_and_forbidden_scan() -> None:
    """Enforces AGPL-3.0, ZeroStubAudit (CI-safe), PRSecurityScanner, lateral movement, FORBIDDEN_ADDED & docs."""
    lateral_guard = _load_module_from_path(
        "test_no_lateral_movement_dyn54", REPO_ROOT / "tests" / "test_no_lateral_movement.py"
    )
    gatekeeper = _load_module_from_path("pr_gatekeeper_dyn54", REPO_ROOT / "scripts" / "pr_gatekeeper.py")
    scanner = PRSecurityScanner()
    fallback_auditor = _FallbackZeroStubAudit()
    changed_files: list[dict[str, Any]] = []

    for rel, path_obj in (
        ("src/hivemind/swarm/hessian_weighted_rank_budget_allocator.py", TARGET_MODULE_PATH),
        ("tests/test_hessian_weighted_rank_budget_allocator_scenarios.py", TEST_FILE_PATH),
    ):
        src_text = path_obj.read_text(encoding="utf-8")
        assert EXPECTED_AGPL_HEADER in src_text[:300], f"Missing AGPL-3.0 header in {rel}"
        assert fallback_auditor.check_file(str(path_obj)) == []
        assert fallback_auditor.audit_python_code(src_text).is_clean is True

        if ZeroStubAudit is not None:
            stub_res = ZeroStubAudit().audit_python_code(src_text)
            assert stub_res.is_clean, f"ZeroStubAudit violations in {rel}: {stub_res.violations}"
            assert stub_res.penalty_energy == 0.0

        assert scanner.scan_python_ast_security(rel, src_text) == []
        assert scanner.scan_text_for_payment_solicitation(src_text, rel) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(src_text, rel) == []
        assert scanner.scan_unicode_trojan_source(src_text, rel) == []
        assert lateral_guard.audit_source_for_lateral_movement(src_text, rel) == []

        synthetic_diff = f"diff --git a/{rel} b/{rel}\n+++ b/{rel}\n" + "\n".join(
            f"+{line}" for line in src_text.splitlines()
        )
        assert gatekeeper.forbidden_scan(gatekeeper.scannable_diff(synthetic_diff)) == []
        changed_files.append(
            {
                "filename": rel,
                "status": "added",
                "additions": len(src_text.splitlines()),
                "patch": "",
                "content": src_text,
            }
        )

    for doc_rel, doc_path in (
        ("docs/NEURO_CONTROLLER_ROADMAP.md", ROADMAP_DOC_PATH),
        ("docs/NEURO_CONTROLLER_IMPLEMENTATION_PLAN.md", PLAN_DOC_PATH),
    ):
        doc_text = doc_path.read_text(encoding="utf-8")
        assert "0.00 EUR / 0.00 USD" in doc_text
        assert "NEURAL-CTRL-DYN-54" in doc_text
        assert "NEURAL-CTRL-DYN-51" in doc_text
        assert "PILOT18" in doc_text
        assert "74.34%" in doc_text
        assert scanner.scan_text_for_payment_solicitation(doc_text, doc_rel) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(doc_text, doc_rel) == []
        assert scanner.scan_unicode_trojan_source(doc_text, doc_rel) == []
        intent = classify_request_intent(doc_text, source_channel="pull_request", changed_files=(doc_rel,))
        assert intent.intent_category == RequestIntentCategory.STANDARD_CONTRIBUTION
        assert intent.is_directive_order is False
        assert intent.protected_paths_touched == ()
        changed_files.append(
            {
                "filename": doc_rel,
                "status": "modified",
                "additions": len(doc_text.splitlines()),
                "patch": "",
                "content": doc_text,
            }
        )

    # Confirm all prior NEURAL-CTRL-DYN-01..51 slice IDs remain preserved in roadmap
    roadmap_text = ROADMAP_DOC_PATH.read_text(encoding="utf-8")
    for idx in range(1, 52):
        assert f"NEURAL-CTRL-DYN-{idx:02d}" in roadmap_text

    telemetry_json = json.dumps(
        {
            "nll_mean": 1.98142,
            "ece_value": 0.02114,
            "bits_per_param": 4.48,
            "hessian_gain_ratio": 0.5981,
            "general_drift_ratio": -0.0280,
            "anse_energy": -0.073691,
        },
        sort_keys=True,
    )
    assert (
        gatekeeper.forbidden_scan(
            f"diff --git a/x.py b/x.py\n+++ b/x.py\n+TELEMETRY = {telemetry_json!r}"
        )
        == []
    )

    pr_title = "feat(swarm): adaptive per-layer D4 Hessian-weighted SVD rank and <1% OFC bit-budget allocator (PILOT18)"
    pr_body = (
        "Implements NEURAL-CTRL-DYN-54 adaptive per-layer D4 diagonal-Hessian SVD rank and <1% OFC "
        "FP16 bit-budget allocator grounded in PILOT18 (Qwen2.5-1.5B NF4 D4+OFC+JS) under ANSE "
        "Delta E < 0, D0 <= +1.0%, <= 4.80 bpp ceiling, and exact 0.0 bitwise rollback."
    )
    pr_intent = classify_request_intent(
        f"{pr_title}\n{pr_body}",
        source_channel="pull_request",
        changed_files=[c["filename"] for c in changed_files],
    )
    assert pr_intent.intent_category == RequestIntentCategory.STANDARD_CONTRIBUTION
    assert pr_intent.is_directive_order is False
    assert pr_intent.protected_paths_touched == ()

    pr_audit = scanner.audit_pull_request(
        pr_number=1254,
        pr_title=pr_title,
        pr_body=pr_body,
        author="xaviercallens",
        changed_files=changed_files,
        commit_messages=[pr_title],
        author_email=None,
    )
    assert pr_audit.passed is True
    assert pr_audit.blocked_merge is False
    assert pr_audit.risk_score == 0
    assert pr_audit.findings == []
