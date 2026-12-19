# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Round-trip, atomicity, fingerprint and schedule tests for the resumable training checkpoints (CPU, tiny tensors)."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch

from hivemind.jepa import training_checkpoint as tc


def test_schedule_every_and_last_step() -> None:
    assert [s for s in range(1, 11) if tc.should_checkpoint(s, 4, 10)] == [4, 8, 10]
    assert [s for s in range(1, 11) if tc.should_checkpoint(s, 0, 10)] == [10]  # disabled except the final save


def test_roundtrip_restores_weights_optimizer_rng_and_history(tmp_path: Path) -> None:
    p = tmp_path / "ck.pt"
    w = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.AdamW([w], lr=0.1)
    (w * 2).sum().backward()
    opt.step()
    rng = random.Random(7)
    rng.random()
    fp = tc.run_fingerprint(domain="rust_verus", lr=0.1)
    tc.save_resume(p, step=12, fingerprint=fp, trainable={"w": w.detach().clone()}, optimizer=opt, rng=rng,
                   history=[{"step": 12.0, "loss": 0.5}])
    got = tc.load_resume(p, fingerprint=fp)
    assert got is not None and got["step"] == 12
    assert torch.allclose(got["trainable"]["w"], w.detach())
    w2 = torch.nn.Parameter(torch.ones(3))
    opt2 = torch.optim.AdamW([w2], lr=0.1)
    opt2.load_state_dict(got["optimizer"])
    assert opt2.state_dict()["state"][0]["step"] == opt.state_dict()["state"][0]["step"]
    rng2 = random.Random()
    tc.restore_rng(rng2, [list(x) if isinstance(x, tuple) else x for x in got["rng_state"][:1]] and got["rng_state"])
    assert rng2.random() == rng.random()  # same next draw as the original generator
    assert got["history"] == [{"step": 12.0, "loss": 0.5}]


def test_missing_or_corrupt_checkpoint_starts_fresh(tmp_path: Path) -> None:
    fp = tc.run_fingerprint(a=1)
    assert tc.load_resume(tmp_path / "none.pt", fingerprint=fp) is None
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a checkpoint")
    assert tc.load_resume(bad, fingerprint=fp) is None


def test_other_run_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "ck.pt"
    tc.save_resume(p, step=3, fingerprint=tc.run_fingerprint(domain="bio"), trainable={}, optimizer=None, rng=None, history=[])
    with pytest.raises(ValueError):
        tc.load_resume(p, fingerprint=tc.run_fingerprint(domain="quantum"))


def test_no_partial_file_is_left_behind(tmp_path: Path) -> None:
    p = tmp_path / "ck.pt"
    tc.save_resume(p, step=1, fingerprint="f", trainable={"x": torch.zeros(2)}, optimizer=None, rng=None, history=[])
    assert [x.name for x in tmp_path.iterdir()] == ["ck.pt"]
