# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""E7b-1 harness tests (CPU only): depth prior, arms, Amendment 1, cached scoring, resume,
statistics, gates and verdicts (incl. the null negative control), receipts and path guard."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from hivemind.core import e7b1_harness as H
from hivemind.core.btm_upcycle import LoopedExpertBackbone, LoopedKVCache
from hivemind.core.e7b1_corpus import _ngram_keys, split_of, verify_corpus, write_synthetic_corpus

ROOT = Path(__file__).resolve().parents[1]
TINY = dataclasses.replace(
    H.SMOKE_PROFILE,
    model=H.ModelConfig(vocab_size=97, hidden_size=16, intermediate_size=32, num_attention_heads=2,
                        num_key_value_heads=2, max_position_embeddings=256),
    seq_len=32, micro_batch=2, grad_accum=2, tokens_per_run=32 * 2 * 2 * 4, r_max=8,
    memory_contexts=(32, 64, 128), latency_prompt=8, latency_new_tokens=2, residual_sequences=4,
    bootstrap_resamples=200, prior_warmup_updates=1,
)


# ----------------------------------------------------------------------------- depth prior


def test_capped_pln_prior_has_target_mean_and_positive_mass() -> None:
    p = H.capped_pln_probs(5.0, 32, 0.5)
    assert p.shape == (32,) and np.all(p > 0)
    assert p.sum() == pytest.approx(1.0, abs=1e-12)
    assert p @ np.arange(1, 33) == pytest.approx(5.0, abs=1e-6)
    assert np.argmax(p) + 1 in (3, 4, 5)  # PLN is right-skewed: mode below the mean


def test_prior_warmup_freezes_logits_then_learns_from_reward() -> None:
    prior = H.LearnedDepthPriorController(5.0, 8, warmup_updates=2, lr=0.05, lambda_entropy=0.0, lambda_mean=0.0)
    start = prior.logits.detach().clone()
    for _ in range(2):
        prior.update([(3, 2.0, 10), (6, 2.0, 10)])
    assert torch.equal(prior.logits.detach(), start)
    p6 = float(prior.probs()[5])
    for _ in range(20):  # depth 6 predicts better (lower CE) than depth 3
        prior.update([(3, 3.0, 10), (6, 1.0, 10)])
    assert float(prior.probs()[5]) > p6


def test_prior_budget_term_pulls_mean_toward_target_and_state_roundtrips() -> None:
    prior = H.LearnedDepthPriorController(5.0, 8, warmup_updates=0, lr=0.05, lambda_entropy=0.0, lambda_mean=1.0)
    with torch.no_grad():
        prior.logits[-1] += 3.0  # push mass to depth 8
    before = abs(prior.expected_depth() - 5.0)
    for _ in range(30):
        prior.update([(4, 2.0, 10), (5, 2.0, 10)])  # equal rewards: only the budget term acts
    assert abs(prior.expected_depth() - 5.0) < before
    clone = H.LearnedDepthPriorController(5.0, 8)
    clone.load_state_dict(prior.state_dict())
    assert [clone.sample() for _ in range(20)] == [prior.sample() for _ in range(20)]


# ----------------------------------------------------------------------------- TBPTT injection gradient


def _plain(loop_steps: int = 5, **kw) -> LoopedExpertBackbone:
    torch.manual_seed(0)
    base = Qwen2ForCausalLM(Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
                                        num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=False))
    return LoopedExpertBackbone(base, loop_steps=loop_steps, per_step_lora_rank=0, **kw)


@pytest.mark.parametrize("injection", ["add", "orthogonal"])
def test_truncated_bptt_keeps_prelude_gradient_only_when_asked(injection: str) -> None:
    ids = torch.randint(0, 64, (2, 12), generator=torch.Generator().manual_seed(0))
    legacy = _plain(input_injection=injection, truncated_bptt_steps=3)
    legacy(ids, labels=ids).loss.backward()
    assert legacy.embed_tokens.weight.grad is None  # unchanged default (existing tests rely on it)
    part2 = _plain(input_injection=injection, truncated_bptt_steps=3, truncated_bptt_detach_injection=False)
    part2(ids, labels=ids).loss.backward()
    assert part2.embed_tokens.weight.grad is not None and part2.embed_tokens.weight.grad.abs().sum() > 0
    assert all(p.grad is not None for p in part2.prelude.parameters())
    with pytest.raises(ValueError, match="truncated_bptt_detach_injection"):
        _plain(truncated_bptt_detach_injection="no")


# ----------------------------------------------------------------------------- arms and Amendment 1


def test_arms_share_parameters_count_and_differ_only_as_preregistered() -> None:
    models = {arm: H.build_arm_model(arm, TINY, 1) for arm in H.ARMS}
    counts = {arm: H.param_counts(m)["total"] for arm, m in models.items()}
    d = TINY.model.hidden_size
    assert counts["A"] == counts["B"] == counts["C"] + d * d + 2 * d  # injector W, Delta_raw, alpha_raw
    a, b, c = models["A"], models["B"], models["C"]
    assert (a.loop_steps, a.input_injection, a.truncated_bptt_steps) == (5, "orthogonal", 3)
    assert (b.loop_steps, b.input_injection, b.truncated_bptt_steps) == (5, "add", 3)
    assert (a.injection_recipe, b.injection_recipe, c.injection_recipe) == ("part2_full", "part2_add", None)
    # Arms A and B: identical initial weights, including the injector; only the projection differs.
    for (n, p), (_, q) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(p, q), n
    assert (c.loop_steps, len(c.prelude) + len(c.core) + len(c.coda)) == (1, 4)
    assert not a.truncated_bptt_detach_injection and a.depth_prior is None and len(a.step_adapters) == 0
    # same seed -> same initial block weights in every arm
    torch.testing.assert_close(a.core[0].mlp.up_proj.weight, c.core[0].mlp.up_proj.weight)


def test_amendment_1_arm_a_keeps_orthoinj_on_math_because_domain_is_never_passed(monkeypatch) -> None:
    model = H.build_arm_model("A", TINY, 1)
    assert model.resolve_input_injection(None) == "orthogonal"
    assert model.resolve_input_injection("math") == "none"  # the E7b-0 guard, which E7b-1 must not trigger
    seen = []
    original = H.E7bLoopedLM.forward

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("domain"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(H.E7bLoopedLM, "forward", spy)
    test = torch.randint(0, 97, (6, 32), generator=torch.Generator().manual_seed(1))
    H.evaluate_arm(model, "A", TINY, test, ["code", "math", "prose"] * 2, torch.device("cpu"))
    stream = _stream(None)
    H.train_arm("A", 1, TINY, stream, Path(_tmp()) / "run", torch.device("cpu"), max_steps=1)
    assert seen and all(d is None for d in seen)


def test_part2_orthoinj_keeps_q_component_exactly_and_is_non_expansive() -> None:
    gen = torch.Generator().manual_seed(0)
    h, q = torch.randn(64, 8, generator=gen, dtype=torch.float64), torch.randn(64, 8, generator=gen, dtype=torch.float64)
    lam = torch.rand(8, generator=gen, dtype=torch.float64) * 0.98 + 0.01  # entries in (0, 1)
    z = H.part2_injection(lam * h, q, project=True, eps=0.0)
    along = (z * q).sum(-1) / (q * q).sum(-1)
    torch.testing.assert_close(along, torch.ones(64, dtype=torch.float64), rtol=0, atol=1e-12)
    for i in range(64):  # ||Q_q Lambda||_2 <= ||Lambda||_2 < 1
        qi = q[i : i + 1].T
        Qq = torch.eye(8, dtype=torch.float64) - qi @ qi.T / (qi.T @ qi)
        assert torch.linalg.matrix_norm(Qq @ torch.diag(lam), ord=2) <= torch.linalg.matrix_norm(torch.diag(lam), ord=2) + 1e-12
    plain = H.part2_injection(lam * h, q, project=False)
    torch.testing.assert_close(plain, lam * h + q)


def test_part2_injector_init_matches_appendix_b4() -> None:
    inj = H.Part2Injector(16)
    delta, lam = inj.delta_and_lambda()
    torch.testing.assert_close(inj.W.weight, torch.eye(16))
    torch.testing.assert_close(delta, torch.full((16,), 0.5 * math.log(5.0)))
    torch.testing.assert_close(torch.exp(inj.alpha_raw), torch.ones(16))
    torch.testing.assert_close(lam, torch.full((16,), 5 ** -0.5))  # retention 1/sqrt(5)
    e, h = torch.randn(3, 16), torch.zeros(3, 16)
    torch.testing.assert_close(inj(h, e, project=True), delta * e)  # zeta^1 = q from h^0 = 0
    model = H.build_arm_model("A", TINY, 1)
    assert model.injector is not None and model.injector.W.weight.requires_grad
    with torch.no_grad():
        assert torch.isfinite(model(torch.randint(0, 97, (1, 10))).logits).all()
    with pytest.raises(ValueError, match="orthoinj_variant"):
        H.build_arm_model("A", dataclasses.replace(TINY, orthoinj_variant="part2"), 1)


def test_part2_recipes_get_injector_gradients_through_truncated_bptt() -> None:
    model = H.build_arm_model("A", TINY, 1)
    ids = torch.randint(0, 97, (2, 12))
    model(ids, labels=ids).loss.backward()
    for p in (model.injector.W.weight, model.injector.delta_raw, model.injector.alpha_raw,
              model.embed_tokens.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0


# ----------------------------------------------------------------------------- cached scoring (§4.3)


def _perturbed(arm: str) -> H.E7bLoopedLM:
    model = H.build_arm_model(arm, TINY, 3).train(False)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.2 * torch.randn_like(p))
    return model


def test_full_cache_scoring_equals_uncached_and_terminal_differs() -> None:
    cpu = torch.device("cpu")
    seqs = torch.randint(0, 97, (3, 32), generator=torch.Generator().manual_seed(4))
    for arm in ("A", "B", "C"):
        model = _perturbed(arm)
        full = H.score_continuations(model, seqs, 16, "full", cpu, batch=2)
        with torch.no_grad():
            logits = model(seqs).logits[:, 15:-1].float()
        ref = torch.nn.functional.cross_entropy(logits.reshape(-1, 97), seqs[:, 16:].reshape(-1), reduction="none")
        np.testing.assert_allclose(full, ref.view(3, -1).mean(1).double().numpy(), atol=1e-5)
        if arm != "C":
            term = H.score_continuations(model, seqs, 16, "terminal", cpu, batch=2)
            assert np.abs(term - full).max() > 1e-6  # terminal sharing is a real, different cache


def test_g0_preflight_and_memory_counts_banks() -> None:
    cpu = torch.device("cpu")
    model = _perturbed("A")
    g0 = H.g0_preflight(model, TINY, cpu)
    assert g0["pass"] and g0["banks_full"] == 12 and g0["banks_terminal"] == 4
    full = H.kv_memory(model, "full", 64, cpu, 97)
    term = H.kv_memory(model, "terminal", 64, cpu, 97)
    assert not full["gpu_measured"] and full["cache_nbytes"] / term["cache_nbytes"] == pytest.approx(3.0)
    curve = H.residual_curve(model, torch.randint(0, 97, (2, 16)), 12, 0.05, cpu, 2)
    assert len(curve["mean"]) == 12 and curve["frac_le_tol_t5"] is not None


# ----------------------------------------------------------------------------- training and resume


_TMP: list[Path] = []


def _tmp() -> str:
    return str(_TMP[-1])


@pytest.fixture(autouse=True)
def _tmpdir(tmp_path):
    _TMP.append(tmp_path)
    yield
    _TMP.pop()


def _stream(path: Path | None) -> H.TrainStream:
    root = Path(_tmp()) if path is None else path
    write_synthetic_corpus(root / "corpus", 97, 32, 4096, 2)
    return H.TrainStream(root / "corpus" / "train.bin")


@pytest.mark.parametrize("arm", ["A", "B"])
def test_resume_is_bit_identical_to_straight_training(tmp_path: Path, arm: str) -> None:
    cpu = torch.device("cpu")
    stream = _stream(tmp_path)
    straight, s1 = H.train_arm(arm, 2, TINY, stream, tmp_path / "straight", cpu)
    H.train_arm(arm, 2, TINY, stream, tmp_path / "resumed", cpu, max_steps=2)
    resumed, s2 = H.train_arm(arm, 2, TINY, stream, tmp_path / "resumed", cpu)
    assert s2["resumed_from_step"] == 2 and s1["steps"] == s2["steps"] == TINY.total_steps
    assert s1["depth_histogram"] == s2["depth_histogram"]
    for (n, p), (_, q) in zip(straight.state_dict().items(), resumed.state_dict().items()):
        assert torch.equal(p, q), n
    if arm == "A":
        assert s1["prior_final_probs"] == s2["prior_final_probs"]


def test_resume_survives_rng_state_with_wrong_dtype(tmp_path: Path) -> None:
    """Regression: resuming on CUDA failed with `RNG state must be a torch.ByteTensor` because
    `torch.load(map_location=cuda)` hands back RNG tensors off the CPU. Simulated here by storing
    the saved RNG tensor with a wrong dtype; resume must still be bit-identical."""
    cpu = torch.device("cpu")
    stream = _stream(tmp_path)
    straight, _ = H.train_arm("A", 2, TINY, stream, tmp_path / "straight", cpu)
    H.train_arm("A", 2, TINY, stream, tmp_path / "resumed", cpu, max_steps=2)
    ck = tmp_path / "resumed" / "ckpt.pt"
    payload = torch.load(ck, map_location=cpu, weights_only=False)
    payload["rng"]["cpu"] = payload["rng"]["cpu"].to(torch.int64)
    with pytest.raises(TypeError):  # the unfixed call would have failed this way
        torch.set_rng_state(payload["rng"]["cpu"])
    torch.save(payload, ck)
    resumed, s2 = H.train_arm("A", 2, TINY, stream, tmp_path / "resumed", cpu)
    assert s2["resumed_from_step"] == 2
    for (n, p), (_, q) in zip(straight.state_dict().items(), resumed.state_dict().items()):
        assert torch.equal(p, q), n


def test_set_rng_state_normalises_device_and_dtype(monkeypatch) -> None:
    seen: dict[str, torch.Tensor] = {}
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda t, device=None: seen.update(cuda=t))
    torch.manual_seed(5)
    state = H._rng_state(torch.device("cpu"))
    cpu_state = state["cpu"].clone()
    state["cpu"] = state["cpu"].to(torch.int64)
    state["cuda"] = cpu_state.to(torch.int16)  # stands in for a tensor that came back off-CPU
    torch.manual_seed(99)
    H._set_rng_state(state, torch.device("cuda", 0))
    assert torch.equal(torch.get_rng_state(), cpu_state)
    assert seen["cuda"].dtype == torch.uint8 and seen["cuda"].device.type == "cpu"
    assert torch.equal(seen["cuda"], cpu_state)


def test_checkpoint_refuses_a_different_config(tmp_path: Path) -> None:
    stream = _stream(tmp_path)
    H.train_arm("C", 1, TINY, stream, tmp_path / "run", torch.device("cpu"), max_steps=1)
    other = dataclasses.replace(TINY, peak_lr=5e-4)
    with pytest.raises(ValueError, match="config differs"):
        H.train_arm("C", 1, other, stream, tmp_path / "run", torch.device("cpu"))


def test_wsd_schedule_shape() -> None:
    cfg = dataclasses.replace(TINY, tokens_per_run=TINY.tokens_per_step * 100)
    lrs = [H.lr_at(s, cfg) for s in range(100)]
    assert lrs[0] < lrs[4] == cfg.peak_lr == lrs[80]
    assert lrs[-1] == pytest.approx(cfg.peak_lr * cfg.min_lr_ratio, rel=0.05)


# ----------------------------------------------------------------------------- statistics and verdicts


def _nll(a_full, a_term, b_full, b_term, c, n=200, noise=0.05, seed_flip=None):
    rng = np.random.default_rng(0)
    base = rng.normal(3.0, 0.3, n)
    out = {"A": {}, "B": {}, "C": {}}
    for s in (1, 2, 3):
        eps = lambda: rng.normal(0, noise, n)  # noqa: E731
        sign = -1 if seed_flip == s else 1
        out["A"][s] = {"full": base + a_full + eps(), "terminal": base + a_full + sign * a_term + eps()}
        out["B"][s] = {"full": base + b_full + eps(), "terminal": base + b_full + b_term + eps()}
        out["C"][s] = {"full": base + c + sign * 0.0 + eps()}
    return out


MEM_OK = {"A": {"full": 300, "terminal": 100}, "B": {"full": 300, "terminal": 100}}
LAT_OK = {"A_terminal_b1": 10.0, "C_full_b1": 5.0, "A_terminal_b4_tps": 300.0, "C_full_b4_tps": 600.0}


def _gates(nll, memory=MEM_OK, latency=LAT_OK, free=5000.0, gpu=True, g0=(True,)):
    stats = H.compute_statistics({a: {s: {m: np.asarray(v) for m, v in d.items()} for s, d in x.items()}
                                  for a, x in nll.items()}, 2000)
    return H.evaluate_gates(stats, list(g0), memory, latency, free, gpu)


def test_clear_win_is_met() -> None:
    gates = _gates(_nll(0.0, 0.005, 0.0, 0.10, 0.20))
    assert gates["verdict"] == "MET" and not gates["G5_latency_caveat"]


def test_negative_control_null_a_equals_b_is_not_met() -> None:
    # A and B degrade identically under terminal KV: CI of dKV(A) - dKV(B) includes 0 -> G1 fails.
    gates = _gates(_nll(0.0, 0.05, 0.0, 0.05, 0.20))
    assert not gates["G1"] and gates["verdict"] == "NOT_MET"


def test_seed_sign_disagreement_is_inconclusive() -> None:
    nll = _nll(0.0, 0.0, 0.0, 0.10, 0.20, noise=0.01)
    # Seed 3: A degrades more than B under sharing (+3 % vs +1 %), while the 3-seed average
    # still gives dKV(A) ~ 1 % < 2 % and dKV(A) - dKV(B) < 0 with a CI excluding 0.
    nll["A"][3]["terminal"] = nll["A"][3]["full"] + 0.03
    nll["B"][3]["terminal"] = nll["B"][3]["full"] + 0.01
    gates = _gates(nll)
    assert gates["G1"] and gates["G2"] and gates["G3"] and not gates["G4"]
    assert gates["details"]["g1_seed_signs"] == [True, True, False]
    assert gates["verdict"] == "INCONCLUSIVE"


def test_inconclusive_when_only_g4_fails() -> None:
    gates = {"G0": True, "G1": True, "G2": True, "G3": True, "G4": False}
    assert H.decide_verdict(gates) == "INCONCLUSIVE"
    assert H.decide_verdict({**gates, "G0": False}) == "INVALID_G0"


def test_g3_needs_real_gpu_memory_and_headroom() -> None:
    nll = _nll(0.0, 0.005, 0.0, 0.10, 0.20)
    assert _gates(nll, gpu=False)["verdict"] == "NOT_MET"  # CPU numbers never pass G3
    assert _gates(nll, free=4000.0)["verdict"] == "NOT_MET"
    weak = {"A": {"full": 200, "terminal": 100}, "B": MEM_OK["B"]}
    assert _gates(nll, memory=weak)["verdict"] == "NOT_MET"


def test_g1_absolute_cap_two_percent() -> None:
    gates = _gates(_nll(0.0, 0.04, 0.0, 0.20, 0.20))  # A better than B but dKV(A) ~ 4 % > 2 %
    assert not gates["G1"] and gates["verdict"] == "NOT_MET"


def test_g5_latency_caveat_flag() -> None:
    slow = {"A_terminal_b1": 30.0, "C_full_b1": 10.0, "A_terminal_b4_tps": 100.0, "C_full_b4_tps": 400.0}
    gates = _gates(_nll(0.0, 0.005, 0.0, 0.10, 0.20), latency=slow)
    assert gates["verdict"] == "MET" and gates["G5_latency_caveat"]


# ----------------------------------------------------------------------------- receipts, paths, plan, corpus


def test_receipt_hash_detects_tampering(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    H.write_receipt(path, {"a": 1, "b": [1.5, 2]})
    assert H.verify_receipt(path)
    body = json.loads(path.read_text())
    body["a"] = 2
    path.write_text(json.dumps(body))
    assert not H.verify_receipt(path)


def test_protected_t4_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        H.check_output_dir("/opt/hivemind/t4/e7b1")
    assert H.check_output_dir(tmp_path) == tmp_path.resolve()


def test_time_estimate_scales_with_tokens_and_looped_costs_more() -> None:
    small = H.estimate_hours(H.profile("prereg", tokens_per_run=10_000_000), 18.0)
    big = H.estimate_hours(H.profile("prereg", tokens_per_run=100_000_000), 18.0)
    assert big["total_hours"] == pytest.approx(10 * small["total_hours"])
    assert big["per_arm"]["A"]["gflop_per_token"] > big["per_arm"]["C"]["gflop_per_token"]


def test_corpus_split_and_ngram_helpers(tmp_path: Path) -> None:
    import hashlib

    splits = [split_of(hashlib.sha256(str(i).encode()).hexdigest()) for i in range(5000)]
    assert {"train", "val", "test"} == set(splits) and 0.01 < splits.count("test") / 5000 < 0.03
    vocab: dict[str, int] = {}
    held = _ngram_keys(" ".join(f"w{i}" for i in range(20)), vocab)
    same = _ngram_keys("x " + " ".join(f"w{i}" for i in range(14)), vocab, grow=False)
    other = _ngram_keys(" ".join(f"z{i}" for i in range(20)), vocab, grow=False)
    assert np.isin(same, held).any() and not np.isin(other, held).any()
    write_synthetic_corpus(tmp_path / "c", 97, 32, 1000, 2)
    verify_corpus(tmp_path / "c")
    (tmp_path / "c" / "train.bin").write_bytes(b"\0" * 10)
    with pytest.raises(ValueError, match="SHA-256"):
        verify_corpus(tmp_path / "c")


def test_end_to_end_tiny_run_writes_receipts_without_verdict(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("e7b1_run", ROOT / "scripts" / "e7b1_run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    cfg = dataclasses.replace(TINY, tokens_per_run=TINY.tokens_per_step * 2)
    write_synthetic_corpus(tmp_path / "corpus", 97, 32, cfg.tokens_per_step * 3, 2)
    final = run.run_experiment(cfg, tmp_path / "corpus", tmp_path / "out", torch.device("cpu"), smoke=True)
    assert final["verdict"] is None and final["smoke_computed_verdict"] == "NOT_MET"  # G3 needs a GPU
    for s in H.SEEDS:
        assert H.verify_receipt(tmp_path / "out" / f"RECEIPT_E7B1_SEED{s}.json")
    assert H.verify_receipt(tmp_path / "out" / "RECEIPT_E7B1_FINAL.json")
    assert set(final["by_domain"]["A"][1]) == {"code", "math", "prose"}


def test_contains_any_matches_numpy_isin() -> None:
    from hivemind.core.e7b1_corpus import contains_any

    rng = np.random.default_rng(0)
    held = np.unique(rng.integers(0, 2**63, 5000, dtype=np.uint64))
    for _ in range(200):
        keys = rng.integers(0, 2**63, int(rng.integers(0, 20)), dtype=np.uint64)
        if rng.random() < 0.3 and keys.size:
            keys[int(rng.integers(0, keys.size))] = held[int(rng.integers(0, held.size))]
        assert contains_any(held, keys) == bool(np.isin(keys, held).any())
    assert not contains_any(np.empty(0, dtype=np.uint64), held)
    assert contains_any(held, held[-1:])  # last element (searchsorted edge)


def test_nonfinite_loss_skips_steps_and_stops_after_the_limit(tmp_path: Path, monkeypatch) -> None:
    stream = _stream(tmp_path)
    cfg = dataclasses.replace(TINY, max_consecutive_nonfinite_steps=2)
    original = H.E7bLoopedLM.forward

    def nan_loss(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        if out.loss is not None:
            out.loss = out.loss * float("nan")
        return out

    monkeypatch.setattr(H.E7bLoopedLM, "forward", nan_loss)
    with pytest.raises(FloatingPointError, match="consecutive"):
        H.train_arm("A", 1, cfg, stream, tmp_path / "run", torch.device("cpu"))
    state = torch.load(tmp_path / "run" / "ckpt.pt", weights_only=False)["train_state"]
    assert state["skipped_steps"] == 2 and state["nonfinite_microbatches"] == 2 * cfg.grad_accum
    fresh = H.build_arm_model("A", cfg, 1)
    saved = torch.load(tmp_path / "run" / "ckpt.pt", weights_only=False)["model"]
    for name, p in fresh.state_dict().items():  # no optimiser step was taken on NaN losses
        assert torch.equal(p, saved[name]), name


def _load_runner():
    spec = importlib.util.spec_from_file_location("e7b1_run_guard", ROOT / "scripts" / "e7b1_run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    return run


FAKE_LEASE = '''
STATE = {"holder": None}
RELEASED = []
def try_acquire(holder, purpose, ttl_s=1800, pid=None):
    if STATE["holder"] not in (None, holder):
        return False
    STATE["holder"] = holder
    return True
def release(holder):
    RELEASED.append(holder)
    if STATE["holder"] == holder:
        STATE["holder"] = None
    return True
def status():
    return dict(STATE)
'''


def _fake_cuda(monkeypatch, free_mib: float, total_mib: float = 15360.0) -> list:
    fractions: list = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (int(free_mib * H.MIB), int(total_mib * H.MIB)))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, device=None: fractions.append(f))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device=None: 0)
    return fractions


def test_gpu_guard_holds_lease_caps_memory_and_releases(tmp_path: Path, monkeypatch) -> None:
    run = _load_runner()
    fake = tmp_path / "gpu_lease.py"
    fake.write_text(FAKE_LEASE)
    monkeypatch.setattr(run, "LEASE_MODULE", fake)  # never the shared /mnt/.../gpu_lease files
    fractions = _fake_cuda(monkeypatch, free_mib=12000.0)
    with run.GpuGuard(torch.device("cuda:0"), 4300, "test") as guard:
        assert guard.lease.STATE["holder"] == run.LEASE_HOLDER
        guard.refresh()
        guard.lease.STATE["holder"] = "someone-else"
        with pytest.raises(RuntimeError, match="lost the GPU lease"):
            guard.refresh()
        guard.lease.STATE["holder"] = run.LEASE_HOLDER
    assert guard.lease.RELEASED == [run.LEASE_HOLDER]
    expected = (12000.0 - 4300 - run.CONTEXT_MARGIN_MIB) / 15360.0
    assert fractions == [pytest.approx(expected)]
    assert guard.min_free_seen == pytest.approx(12000.0)


def test_gpu_guard_refuses_low_headroom_and_releases_the_lease(tmp_path: Path, monkeypatch) -> None:
    run = _load_runner()
    fake = tmp_path / "gpu_lease.py"
    fake.write_text(FAKE_LEASE)
    monkeypatch.setattr(run, "LEASE_MODULE", fake)
    _fake_cuda(monkeypatch, free_mib=4500.0)
    guard = run.GpuGuard(torch.device("cuda:0"), 4300, "test")
    with pytest.raises(RuntimeError, match="headroom"):
        guard.__enter__()
    assert guard.lease.RELEASED == [run.LEASE_HOLDER] and guard.lease.STATE["holder"] is None
    # mid-run: free VRAM dropping under 4,300 MiB aborts
    _fake_cuda(monkeypatch, free_mib=9000.0)
    with run.GpuGuard(torch.device("cuda:0"), 4300, "test") as guard2:
        _fake_cuda(monkeypatch, free_mib=4000.0)
        with pytest.raises(RuntimeError, match="4300"):
            guard2.check()
    # lease held by another project -> refuse before touching the GPU
    busy_file = tmp_path / "busy_lease.py"
    busy_file.write_text(FAKE_LEASE.replace('STATE = {"holder": None}', 'STATE = {"holder": "other"}'))
    monkeypatch.setattr(run, "LEASE_MODULE", busy_file)
    fractions = _fake_cuda(monkeypatch, free_mib=12000.0)
    with pytest.raises(RuntimeError, match="busy"):
        run.GpuGuard(torch.device("cuda:0"), 4300, "test").__enter__()
    assert fractions == []


def test_g0_rechecked_with_part2_recipes_incl_negative_control() -> None:
    spec = importlib.util.spec_from_file_location("e7b1_gate_g0_part2", ROOT / "scripts" / "e7b1_gate_g0_part2.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    result = gate.measure()
    assert result["verdict"] == "MET"
    for arm in ("A", "B"):
        row = result["arms"][arm]
        assert row["checks"] == {"full_cache_equivalence": True, "terminal_memory_ratio": True,
                                 "negative_control_fails_equivalence": True}
        assert row["full_cache_max_abs_delta"] <= 1e-4 and row["terminal_memory_ratio"] <= 4 / 12 + 0.05
    assert result["arms"]["A"]["injection_recipe"] == "part2_full"
    assert result["arms"]["B"]["injection_recipe"] == "part2_add"


def test_hard_stop_checkpoints_writes_aborted_receipt_and_resumes(tmp_path: Path) -> None:
    run = _load_runner()
    cfg = dataclasses.replace(TINY, tokens_per_run=TINY.tokens_per_step * 4)
    write_synthetic_corpus(tmp_path / "corpus", 97, 32, cfg.tokens_per_step * 5, 2)

    class StopAfter:
        spec = "test"

        def __init__(self, n: int) -> None:
            self.calls, self.n = 0, n

        def check(self, *_args) -> None:
            self.calls += 1
            if self.calls > self.n:
                raise H.HardStop("hard stop (test)")

    out = tmp_path / "out"
    aborted = run.run_experiment(cfg, tmp_path / "corpus", out, torch.device("cpu"), smoke=True, window=StopAfter(3),
                                 seeds=(1,), arms=("A",))
    assert aborted["status"] == "ABORTED_HARD_STOP" and aborted["verdict"] is None and aborted["resumable"]
    receipts = list(out.glob("RECEIPT_E7B1_ABORTED_*.json"))
    assert len(receipts) == 1 and H.verify_receipt(receipts[0])
    state = torch.load(out / "run_A_seed1" / "ckpt.pt", weights_only=False)["train_state"]
    assert 0 < state["step"] < cfg.total_steps
    resumed = run.run_experiment(cfg, tmp_path / "corpus", out, torch.device("cpu"), smoke=True, seeds=(1,), arms=("A",))
    assert resumed.get("partial") and json.loads((out / "eval_A_seed1.json").read_text())["train"]["resumed_from_step"] == state["step"]


def test_run_window_parsing_and_bounds() -> None:
    run = _load_runner()
    import datetime as dt

    now = dt.datetime(2026, 12, 21, 8, 0, tzinfo=dt.timezone.utc)
    w = run.RunWindow("07:00-16:30", now=now)
    assert w.inside(now) and not w.inside(now.replace(hour=16, minute=30)) and not w.inside(now.replace(hour=6))
    assert w.hours_left(now) == pytest.approx(8.5)
    with pytest.raises(SystemExit):
        run.RunWindow("16:30-07:00")
    with pytest.raises(SystemExit):
        run.RunWindow("7h-16h")
