# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Target-weighted replay rounds (opt-in) and the chained learning-rate cap for BOINC QLoRA MoE workunits."""

from __future__ import annotations

import sys
import types

import pytest

from hivemind.boinc.real_client import moe_work as mw


@pytest.mark.parametrize("target_index", range(6))
def test_replay_counts_weight_the_target_and_keep_every_domain(target_index: int) -> None:
    c = mw.replay_counts(64, target_index, 6)
    assert sum(c) == 64 and len(c) == 6 and min(c) >= 1
    assert c[target_index] == 19  # the 19/64 split of the rescued October variant
    others = [x for i, x in enumerate(c) if i != target_index]
    assert max(others) - min(others) <= 1 and sum(others) == 45


@pytest.mark.parametrize("n", [6, 7, 12, 64, 128])
def test_replay_counts_sum_to_n_for_any_size(n: int) -> None:
    c = mw.replay_counts(n, 2, 6)
    assert sum(c) == n and min(c) >= 1


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [((5, 0, 6), {}), ((64, 6, 6), {}), ((64, -1, 6), {}), ((64, 0, 1), {}), ((64, 0, 6), {"target_share": 1.0}),
     ((64, 0, 6), {"target_share": 0}), ((True, 0, 6), {}), ((64.0, 0, 6), {})],
)
def test_replay_counts_reject_bad_input(args: tuple, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        mw.replay_counts(*args, **kwargs)


@pytest.fixture()
def fake_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """No Hugging Face download: a stub tokenizer and per-domain token ids that encode their domain."""
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: object())
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    order = list(mw.DOMAIN_ORDER)

    def fake_ids(tok, domain: str, role: str, shard_index: int, need: int) -> list[int]:
        base = (order.index(domain) + 1) * 1_000_000 + (500_000 if role == "eval" else 0)
        return [base + i for i in range(need)]

    monkeypatch.setattr(mw, "domain_ids", fake_ids)


def _domain_of(chunk: list[int]) -> str:
    return mw.DOMAIN_ORDER[chunk[0] // 1_000_000 - 1]


def test_a_replay_round_mixes_all_six_and_weights_the_target(fake_tokenizer: None) -> None:
    spec = mw.build_train_spec("wu_replay", domain="biomed", n_seq=64, seq_len=8, n_eval=2, replay=True)
    doms = [_domain_of(c) for c in spec["train_tokens"]]
    assert len(doms) == 64 and doms.count("biomed") == 19
    assert set(doms) == set(mw.MIX_DOMAINS)
    assert doms[:6] != ["biomed"] * 6  # interleaved, not one contiguous block
    assert sorted(spec["eval_sets"]) == sorted(mw.MIX_DOMAINS)
    assert spec["replay"]["target"] == "biomed" and spec["replay"]["counts"]["biomed"] == 19


def test_the_default_round_is_unchanged(fake_tokenizer: None) -> None:
    spec = mw.build_train_spec("wu_default", domain="biomed", n_seq=16, seq_len=8, n_eval=2)
    assert {_domain_of(c) for c in spec["train_tokens"]} == {"biomed"}
    assert "replay" not in spec and "chained_lr_cap" not in spec and spec["lr"] == 2e-4
    assert sorted(spec["eval_sets"]) == sorted(mw.DOMAIN_ORDER)


def test_the_lr_cap_applies_only_to_chained_rounds(fake_tokenizer: None) -> None:
    chained = mw.build_train_spec("wu_c", domain="news", n_seq=12, seq_len=8, n_eval=2, start_adapter_sha256="a" * 64, chained_lr_cap=2.5e-5)
    first = mw.build_train_spec("wu_f", domain="news", n_seq=12, seq_len=8, n_eval=2, chained_lr_cap=2.5e-5)
    assert chained["lr"] == 2.5e-5 and chained["chained_lr_cap"] == 2.5e-5
    assert first["lr"] == 2e-4 and "chained_lr_cap" not in first


@pytest.mark.parametrize(
    "kwargs",
    [{"domain": mw.MIX, "replay": True}, {"domain": "french", "replay": "yes"}, {"domain": "news", "chained_lr_cap": 0},
     {"domain": "news", "chained_lr_cap": True}, {"domain": "news", "chained_lr_cap": 2.0}],
)
def test_bad_replay_or_cap_arguments_are_refused(fake_tokenizer: None, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        mw.build_train_spec("wu_bad", n_seq=12, seq_len=8, n_eval=2, **kwargs)


def test_the_work_generator_keeps_replay_off_by_default() -> None:
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "scripts/t4_workgen.py").read_text(encoding="utf-8")
    assert '"--replay", action="store_true"' in src and '"--chained-lr-cap", type=float, default=None' in src
    assert "replay=bool(a.replay) and domain != MIX" in src
