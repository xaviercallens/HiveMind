# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""The rented-GPU benchmark's arithmetic and the recipe it times (no GPU needed)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("bench_moe_round", REPO / "deploy/cloud_gpu/bench_moe_round.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_per_round_cancels_setup_time() -> None:
    # 1 round took 400 s (download + load + 1 round), 6 rounds took 650 s -> 50 s per round
    assert bench.per_round_seconds(400.0, 650.0, 5) == pytest.approx(50.0)


@pytest.mark.parametrize("args", [(400.0, 650.0, 0), (400.0, 300.0, 5)])
def test_per_round_refuses_bad_input(args) -> None:
    with pytest.raises(ValueError):
        bench.per_round_seconds(*args)


def test_costs_and_speedup() -> None:
    c = bench.costs(60.0, 1.19)  # 1 min per round at $1.19/h
    assert c["usd_per_round"] == pytest.approx(0.0198, abs=1e-4)
    assert c["usd_per_arm"] == pytest.approx(0.595, abs=1e-3)
    assert c["minutes_per_arm"] == 30.0
    assert c["speedup_vs_t4"] == 3.0  # T4 reference: 3.0 min per round


def test_recipe_flags_exist_in_the_worker() -> None:
    worker = (REPO / "scripts/gcp_t4_crowd_diloco_worker.py").read_text(encoding="utf-8")
    flags = [a for a in bench.RECIPE + bench.REAL_DATA if a.startswith("--")]
    for f in flags + ["--tokenizer-json", "--data-cache-dir", "--rounds", "--work-dir", "--cache-dir"]:
        assert f'"{f}"' in worker, f


def test_bootstrap_needs_no_secret() -> None:
    text = (REPO / "deploy/cloud_gpu/bootstrap.sh").read_text(encoding="utf-8")
    for word in ("HF_TOKEN", "HIVEMIND_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "ssh-rsa", "BEGIN "):
        assert word not in text
    assert "https://github.com/xaviercallens/HiveMind.git" in text
