"""--grad-checkpoint must give the same LoRA gradients as plain backprop (tiny random Qwen2, CPU)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")


def _lora_grads(checkpoint: bool) -> dict:
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    model = transformers.Qwen2ForCausalLM(cfg)
    if checkpoint:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    torch.manual_seed(1)
    model = peft.get_peft_model(model, peft.LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj", "o_proj"]))
    for n, p in model.named_parameters():  # LoRA B starts at zero: make it non-zero so every LoRA weight gets a gradient
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.02)
    model.train()
    ids = torch.randint(0, 64, (1, 24), generator=torch.Generator().manual_seed(2))
    model(input_ids=ids, labels=ids).loss.backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}


def test_same_gradients_with_and_without_checkpointing() -> None:
    plain, ckpt = _lora_grads(False), _lora_grads(True)
    assert plain.keys() == ckpt.keys() and plain
    assert all(torch.allclose(plain[k], ckpt[k], atol=1e-6) for k in plain)
    assert any(float(g.abs().sum()) > 0 for g in ckpt.values())


def test_negative_control_detects_a_change() -> None:
    plain = _lora_grads(False)
    shifted = {k: v + 1e-3 for k, v in plain.items()}
    assert not all(torch.allclose(plain[k], shifted[k], atol=1e-6) for k in plain)
