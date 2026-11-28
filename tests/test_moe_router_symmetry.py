# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""A zero router is a top-k tie (LL.md lesson 18): opt-in seeded router init, and the worker refuses a frozen zero router."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest
import torch

from hivemind.swarm.crowdgpt_live_runtime import CrowdV1RuntimeConfig, CrowdV1WithEngram
from hivemind.swarm.crowdgpt_moe_opendiloco import (
    upcycle_crowd_v1_to_sparse_moe,
    zero_router_layer_count,
)

REPO = Path(__file__).resolve().parent.parent


def _dense(seed: int = 20261128) -> CrowdV1WithEngram:
    torch.manual_seed(seed)
    m = CrowdV1WithEngram(CrowdV1RuntimeConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                               num_key_value_heads=2, head_dim=8, intermediate_size=64,
                                               max_position_embeddings=64, engram_buckets=64))
    m.eval()
    return m


def _logits(m: torch.nn.Module) -> torch.Tensor:
    with torch.no_grad():
        return m(torch.tensor([[3, 5, 7, 11, 13, 17, 19, 23]]))[0]


def _routes(m: CrowdV1WithEngram, layer: int = 0) -> set[tuple[int, ...]]:
    mlp = m.blocks[layer].mlp
    x = torch.randn(64, mlp.hidden_size, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        idx = torch.topk(torch.sigmoid(mlp.router(x)), k=mlp.top_k, dim=-1).indices
    return {tuple(sorted(int(i) for i in r)) for r in idx.tolist()}


def test_default_router_is_zero_and_routes_every_token_the_same() -> None:
    m = _dense()
    upcycle_crowd_v1_to_sparse_moe(m, num_experts=8, top_k=2, lora_rank=2)
    assert zero_router_layer_count(m) == 2
    assert len(_routes(m)) == 1  # one tie-break pair for every token: the symptom of lesson 18


def test_seeded_router_init_breaks_the_tie_and_keeps_step0_identity() -> None:
    dense = _dense()
    a, b = copy.deepcopy(dense), copy.deepcopy(dense)
    upcycle_crowd_v1_to_sparse_moe(a, num_experts=8, top_k=2, lora_rank=2, router_init_std=0.02)
    upcycle_crowd_v1_to_sparse_moe(b, num_experts=8, top_k=2, lora_rank=2, router_init_std=0.02)
    assert zero_router_layer_count(a) == 0
    assert len(_routes(a)) > 1  # tokens are routed to different experts
    for la, lb in zip(a.blocks, b.blocks):  # deterministic: same seed, same router
        assert torch.equal(la.mlp.router.weight, lb.mlp.router.weight)
    assert not torch.equal(a.blocks[0].mlp.router.weight, a.blocks[1].mlp.router.weight)  # per-layer seeds
    assert torch.allclose(_logits(a), _logits(dense), atol=1e-5)  # LoRA B = 0: still the dense model at step 0
    assert float(a.blocks[0].mlp.router.weight.std()) == pytest.approx(0.02, rel=0.25)


@pytest.mark.parametrize("bad", [-0.01, float("nan"), float("inf")])
def test_bad_router_init_std_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="router_init_std"):
        upcycle_crowd_v1_to_sparse_moe(_dense(), num_experts=8, top_k=2, lora_rank=2, router_init_std=bad)


def _worker():
    spec = importlib.util.spec_from_file_location("gcp_t4_worker_router_sym", REPO / "scripts/gcp_t4_crowd_diloco_worker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_worker_refuses_a_frozen_zero_router(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = _worker().main(["--mode", "moe-opendiloco-round", "--small-arch", "--cpu-only", "--no-save-safetensors",
                         "--rounds", "1", "--router-lr-scale", "0", "--work-dir", str(tmp_path)])
    assert rc == 2
    assert "all-zero router" in capsys.readouterr().err
