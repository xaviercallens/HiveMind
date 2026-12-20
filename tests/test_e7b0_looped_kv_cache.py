"""E7b-0 gate G0: real full / terminal KV cache and the OrthoInj math-vs-code guard."""

from __future__ import annotations

import pytest
import torch

from hivemind.core.btm_upcycle import ORTHO_INJ_ACTIVE_DOMAINS, LoopedExpertBackbone, LoopedKVCache
from hivemind.jepa.gwaya2_jepax4_interlock import MATH_INJECTION_GUARD_DOMAINS
from scripts.e7b0_gate_g0 import (
    MAX_ABS_DELTA,
    MAX_MEMORY_RATIO,
    MIN_CONTEXT,
    OffByOnePositionCache,
    build_model,
    compare,
    decode,
    tokens,
)
from tests.test_looped_expert_backbone import _upcycled_moe


@pytest.mark.parametrize("injection", ["orthogonal", "add", "none"])
@pytest.mark.parametrize("prefill", [0, 9])
def test_full_cache_matches_uncached_forward(injection: str, prefill: int) -> None:
    row = compare(build_model(injection=injection), 16, prefill, LoopedKVCache("full"), batch=2)
    assert row["max_abs_delta_all"] <= MAX_ABS_DELTA
    assert row["kv_banks"] == 12  # 1 prelude + 2 core x 5 passes + 1 coda


def test_full_cache_matches_uncached_forward_on_a_sparse_moe() -> None:
    looped = LoopedExpertBackbone(_upcycled_moe(), loop_steps=3, input_injection="orthogonal").train(False)
    assert compare(looped, 14, 8, LoopedKVCache("full"))["max_abs_delta_all"] <= MAX_ABS_DELTA


def test_g0_long_context_equivalence_and_memory_ratio() -> None:
    looped = build_model()
    full = compare(looped, MIN_CONTEXT + 4, MIN_CONTEXT, LoopedKVCache("full"))
    terminal = compare(looped, MIN_CONTEXT + 4, MIN_CONTEXT, LoopedKVCache("terminal"))
    assert full["max_abs_delta_all"] <= MAX_ABS_DELTA
    assert terminal["kv_banks"] == 4
    assert terminal["kv_bytes"] / full["kv_bytes"] <= MAX_MEMORY_RATIO
    # 4 banks x (K, V) x batch 1 x 1 kv head x length x head_dim 16 x 4 bytes: nothing extra is retained.
    assert terminal["kv_bytes"] == 4 * 2 * (MIN_CONTEXT + 4) * 16 * 4


def test_terminal_cache_prefill_is_exact_and_decode_deviates() -> None:
    row = compare(build_model(), 16, 9, LoopedKVCache("terminal"))
    assert row["max_abs_delta_prefill"] <= MAX_ABS_DELTA
    assert row["max_abs_delta_decode"] > MAX_ABS_DELTA  # an approximation, not an equivalence


def test_terminal_cache_is_exact_with_a_single_pass() -> None:
    looped = LoopedExpertBackbone(build_model().source_model, loop_steps=1, per_step_lora_rank=0).train(False)
    assert compare(looped, 12, 0, LoopedKVCache("terminal"))["max_abs_delta_all"] <= MAX_ABS_DELTA


def test_negative_control_the_equivalence_check_can_fail() -> None:
    row = compare(build_model(), 16, 9, OffByOnePositionCache("full"))
    assert row["max_abs_delta_prefill"] <= MAX_ABS_DELTA
    assert row["max_abs_delta_decode"] > MAX_ABS_DELTA  # same threshold as the gate


def test_guard_domains_agree_with_the_interlock() -> None:
    assert not ORTHO_INJ_ACTIVE_DOMAINS & MATH_INJECTION_GUARD_DOMAINS
    looped = build_model()
    for domain in MATH_INJECTION_GUARD_DOMAINS:
        assert looped.resolve_input_injection(domain) == "none"


@torch.no_grad()
def test_ortho_inj_is_off_on_math_domains_and_on_for_code_and_context() -> None:
    looped, ids = build_model(), tokens(10)
    off = build_model(injection="none")(ids).logits
    on = looped(ids).logits
    assert not torch.allclose(on, off)
    for domain in ("lean4", "physics", "math", " Math ", "security", "unheard-of"):
        assert torch.equal(looped(ids, domain=domain).logits, off), domain
        for mode in ("full", "terminal"):
            cached = decode(looped, ids, LoopedKVCache(mode), 6, domain)
            reference = decode(build_model(injection="none"), ids, LoopedKVCache(mode), 6)
            assert torch.equal(cached, reference), (domain, mode)
    for domain in ("code", "context", "CODE"):
        assert torch.equal(looped(ids, domain=domain).logits, on), domain
    additive = build_model(injection="add")
    assert additive.resolve_input_injection("math") == "add"  # the guard governs OrthoInj only
    with pytest.raises(TypeError, match="domain"):
        looped(ids, domain=3)


@torch.no_grad()
def test_cache_is_bound_to_model_batch_and_injection() -> None:
    looped, cache = build_model(), LoopedKVCache("full")
    looped(tokens(4), past_key_values=cache, domain="code", attention_mask=torch.ones(1, 4))
    for model, ids, domain in ((build_model(), tokens(1), "code"), (looped, tokens(1, batch=2), "code"),
                               (looped, tokens(1), "math")):
        with pytest.raises(ValueError, match="different model"):
            model(ids, past_key_values=cache, domain=domain)
    assert cache.seq_len == 4


def test_unsupported_cached_calls_are_rejected() -> None:
    looped, ids = build_model(), tokens(4)
    with pytest.raises(ValueError, match="mode"):
        LoopedKVCache("shared")
    with pytest.raises(ValueError, match="inference only"):
        looped(ids, past_key_values=LoopedKVCache())
    with torch.no_grad():
        with pytest.raises(ValueError, match="inference only"):
            looped.train()(ids, past_key_values=LoopedKVCache())
        looped.eval()
        with pytest.raises(TypeError, match="LoopedKVCache"):
            looped(ids, past_key_values=())
        with pytest.raises(ValueError, match="labels"):
            looped(ids, labels=ids, past_key_values=LoopedKVCache())
        with pytest.raises(ValueError, match="padding"):
            looped(ids, attention_mask=torch.tensor([[0, 1, 1, 1]]), past_key_values=LoopedKVCache())
        halting = LoopedExpertBackbone(looped.source_model, loop_steps=2, fixed_point_tol=0.1).train(False)
        with pytest.raises(ValueError, match="fixed_point_tol"):
            halting(ids, past_key_values=LoopedKVCache())
