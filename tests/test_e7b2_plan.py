# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""E7b-2 plan and primary-statistic tests (CPU only, no GPU, no training)."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from transformers import Qwen2ForCausalLM  # noqa: F401  (import before any meta-device context)

from hivemind.core import e7b1_harness as H
from hivemind.core import e7b2_plan as P

ROOT = Path(__file__).resolve().parents[1]
PREREG = dataclasses.replace(H.PREREG_PROFILE, micro_batch=4, grad_accum=8, tokens_per_run=100_000_000)


def _script():
    spec = importlib.util.spec_from_file_location("e7b1_run_e7b2", ROOT / "scripts" / "e7b1_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plan_hours_reproduces_the_hand_calculation_from_measured_times() -> None:
    assert PREREG.total_steps == 3051
    ab = P.plan_hours(PREREG, ("A", "B"), (1, 2))
    assert ab["per_arm"]["A"]["hours_per_run"] == pytest.approx(3051 * 3.3 / 3600)  # 2.80 h
    assert ab["train_hours"] == pytest.approx(4 * 3051 * 3.3 / 3600)
    c = P.plan_hours(PREREG, ("C",), (1,))
    assert c["per_arm"]["C"]["hours_per_run"] == pytest.approx(1.5, abs=0.01)
    d1 = ab["train_hours"] + c["train_hours"]
    assert d1 == pytest.approx(12.7, abs=0.05)
    assert "measured" in ab["basis"] and "not measured" not in ab["basis"]
    assert ab["total_hours_with_assumed_eval_overhead"] == pytest.approx(ab["train_hours"] * 1.05)


def test_plan_hours_for_350m_is_scaled_and_labelled_not_measured() -> None:
    big = dataclasses.replace(PREREG, model=H.ModelConfig(hidden_size=2048, intermediate_size=6144,
                                                          num_attention_heads=32, num_key_value_heads=32))
    r = P.plan_hours(big, ("A", "B", "C"), (1,))
    assert "not measured" in r["basis"]
    assert r["flops_scale_vs_120m"]["A"] == pytest.approx(3.51, abs=0.02)
    assert r["flops_scale_vs_120m"]["C"] == pytest.approx(3.19, abs=0.02)
    assert r["per_arm"]["A"]["hours_per_run"] == pytest.approx(9.8, abs=0.1)


def test_plan_hours_rejects_unknown_arm() -> None:
    with pytest.raises(ValueError):
        P.plan_hours(PREREG, ("D",), (1,))


def _nll(rng, n, shift, seed_shift=0.0):
    return rng.normal(3.0 + shift + seed_shift, 0.3, n)


def test_primary_met_when_a_is_better_in_every_seed() -> None:
    rng = np.random.default_rng(0)
    base = {s: rng.normal(3.4, 0.3, 384) for s in (1, 2, 3)}
    a = {s: base[s] - 0.06 + rng.normal(0, 0.01, 384) for s in base}
    stat = P.primary_statistic(a, base, resamples=500)
    assert all(v["passes"] for v in stat["per_seed"].values())
    assert P.primary_verdict(stat)["verdict"] == "MET"


def test_primary_sign_flip_across_seeds_is_inconclusive_not_met() -> None:
    """The E7b-1 pattern: -0.060, +0.054, -0.057."""
    rng = np.random.default_rng(1)
    b = {s: rng.normal(3.4, 0.3, 384) for s in (1, 2, 3)}
    shift = {1: -0.060, 2: 0.054, 3: -0.057}
    a = {s: b[s] + shift[s] + rng.normal(0, 0.005, 384) for s in b}
    stat = P.primary_statistic(a, b, resamples=500)
    assert [v["passes"] for v in stat["per_seed"].values()] == [True, False, True]
    assert P.primary_verdict(stat)["verdict"] == "INCONCLUSIVE"
    assert stat["seed_sd"] == pytest.approx(0.065, abs=0.01)


def test_primary_not_met_when_a_equals_b_and_when_a_is_worse() -> None:
    rng = np.random.default_rng(2)
    b = {s: rng.normal(3.4, 0.3, 384) for s in (1, 2, 3)}
    same = P.primary_statistic({s: b[s].copy() for s in b}, b, resamples=200)
    worse = P.primary_statistic({s: b[s] + 0.05 for s in b}, b, resamples=200)
    assert P.primary_verdict(same)["verdict"] == "NOT_MET"
    assert P.primary_verdict(worse)["verdict"] == "NOT_MET"


def test_margin_is_required_not_just_a_ci_below_zero() -> None:
    rng = np.random.default_rng(3)
    b = {s: rng.normal(3.4, 0.3, 384) for s in (1, 2, 3)}
    a = {s: b[s] - 0.01 for s in b}  # tiny but exactly consistent: CI below 0, |d| < delta = 0.02
    stat = P.primary_statistic(a, b, resamples=200)
    assert stat["per_seed"]["1"]["ci95"][1] < 0
    assert P.primary_verdict(stat)["verdict"] == "NOT_MET"
    assert P.primary_verdict(P.primary_statistic(a, b, delta=0.005, resamples=200))["verdict"] == "MET"


def test_early_stop_rules_after_two_seeds() -> None:
    rng = np.random.default_rng(4)
    b = {s: rng.normal(3.4, 0.3, 384) for s in (1, 2)}
    none = P.primary_verdict(P.primary_statistic({s: b[s] + 0.1 for s in b}, b, resamples=200))
    assert none == {"verdict": "NOT_MET", "early_stop": True, "seeds_run": 2}
    one = P.primary_verdict(P.primary_statistic({1: b[1] - 0.1, 2: b[2] + 0.1}, b, resamples=200))
    assert one["verdict"] == "INCONCLUSIVE" and one["early_stop"]
    both = P.primary_verdict(P.primary_statistic({s: b[s] - 0.1 for s in b}, b, resamples=200))
    assert both["verdict"] is None and "stage 2" in both["next"]  # MET is not claimable with 2 seeds


def test_primary_statistic_refuses_different_test_sets() -> None:
    with pytest.raises(ValueError):
        P.primary_statistic({1: np.zeros(5)}, {1: np.zeros(6)}, resamples=10)
    with pytest.raises(ValueError):
        P.primary_statistic({1: np.zeros(5)}, {2: np.zeros(5)}, resamples=10)


def test_load_terminal_nll_checks_receipt_hashes(tmp_path: Path) -> None:
    for arm in ("A", "B"):
        H.write_receipt(tmp_path / f"eval_{arm}_seed1.json", {"seed": 1, "nll": {"terminal": [1.0, 2.0], "full": [1.0, 2.0]}})
    got = P.load_terminal_nll(tmp_path, "A")
    assert list(got) == [1] and got[1].tolist() == [1.0, 2.0]
    p = tmp_path / "eval_B_seed1.json"
    p.write_text(p.read_text().replace("2.0", "2.5"))
    with pytest.raises(ValueError, match="hash"):
        P.load_terminal_nll(tmp_path, "B")


def test_script_arms_seeds_and_config_overrides() -> None:
    run = _script()
    assert run.parse_arms_seeds("A,B", "1,2") == (("A", "B"), (1, 2))
    for bad in (("A,D", "1"), ("", "1"), ("A", ""), ("A", "1,1"), ("A", "x")):
        with pytest.raises(SystemExit):
            run.parse_arms_seeds(*bad)
    ns = argparse.Namespace(profile="prereg", model_size="350m", micro_batch=2, grad_accum=16)
    cfg = run.config_from_args(ns, 100_000_000)
    assert cfg.model.hidden_size == 2048 and cfg.tokens_per_step == 32768 and cfg.total_steps == 3051
    with pytest.raises(SystemExit):  # changes tokens per step
        run.config_from_args(argparse.Namespace(profile="prereg", model_size=None, micro_batch=4, grad_accum=4), 1)
    assert run.config_from_args(argparse.Namespace(profile="smoke"), None).profile == "smoke"


def test_cli_plan_prints_measured_hours_and_analyze_runs(tmp_path: Path, capsys) -> None:
    run = _script()
    assert run.main(["plan", "--tokens-per-run", "100000000", "--arms", "A,B", "--seeds", "1,2",
                     "--micro-batch", "4", "--grad-accum", "8"]) == 0
    out = capsys.readouterr().out
    assert '"train_hours": 11.1' in out and "measured E7b-1 T4 step times" in out
    rng = np.random.default_rng(5)
    for s in (1, 2):
        b = rng.normal(3.4, 0.3, 64)
        H.write_receipt(tmp_path / f"eval_B_seed{s}.json", {"seed": s, "nll": {"terminal": b.tolist()}})
        H.write_receipt(tmp_path / f"eval_A_seed{s}.json", {"seed": s, "nll": {"terminal": (b - 0.1).tolist()}})
    assert run.main(["analyze-e7b2", "--runs", str(tmp_path), "--resamples", "200"]) == 0
    assert '"seeds_run": 2' in capsys.readouterr().out
