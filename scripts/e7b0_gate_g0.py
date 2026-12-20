# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""E7b-0 gate G0 on CPU: cached decoding of `LoopedExpertBackbone` (random tiny Qwen2).

Thresholds are fixed by docs/E7B_LOOPED_BACKBONE_TERMINAL_KV_PREREGISTRATION.md §5.
`tests/test_e7b0_looped_kv_cache.py` uses the same helpers. Running this file writes
artifacts/experiments/E_E7B0_GATE_G0_<date>.json.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONPATH=src python scripts/e7b0_gate_g0.py
"""

from __future__ import annotations

import datetime
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import torch
import transformers

from hivemind.core.btm_upcycle import LoopedExpertBackbone, LoopedKVCache
from hivemind.core.quantization import build_local_qwen2_backbone

ROOT = Path(__file__).resolve().parents[1]
MAX_ABS_DELTA = 1e-4
MIN_CONTEXT = 2048
MAX_MEMORY_RATIO = 4 / 12 + 0.05
VOCAB = 128
PREREG = "docs/E7B_LOOPED_BACKBONE_TERMINAL_KV_PREREGISTRATION.md"


def build_model(seed: int = 7, injection: str = "orthogonal", lora_rank: int = 4) -> LoopedExpertBackbone:
    """`1 + 2 x 5 + 1` sandwich (12 logical, 4 physical blocks) with non-identity step adapters."""
    model, _, _ = build_local_qwen2_backbone(
        seed=seed, vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, device=torch.device("cpu"), use_4bit_nf4_if_cuda=False,
    )
    looped = LoopedExpertBackbone(model, loop_steps=5, per_step_lora_rank=lora_rank, input_injection=injection)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for adapter in looped.step_adapters:
            adapter.up.weight.copy_(0.05 * torch.randn(adapter.up.weight.shape, generator=generator))
    return looped.eval()


def tokens(length: int, batch: int = 1, seed: int = 0) -> torch.Tensor:
    return torch.randint(0, VOCAB, (batch, length), generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def decode(looped, ids: torch.Tensor, cache: LoopedKVCache, prefill: int, domain: str | None = None) -> torch.Tensor:
    """Prefill `prefill` tokens (0 = none), then feed the rest one at a time."""
    logits = []
    if prefill:
        logits.append(looped(ids[:, :prefill], past_key_values=cache, domain=domain).logits)
    for i in range(prefill, ids.shape[1]):
        logits.append(looped(ids[:, i : i + 1], past_key_values=cache, domain=domain).logits)
    return torch.cat(logits, dim=1)


@torch.no_grad()
def compare(looped, length: int, prefill: int, cache: LoopedKVCache, batch: int = 1, domain: str | None = "code") -> dict:
    """Cached logits against one uncached forward over the same full sequence."""
    ids = tokens(length, batch)
    reference = looped(ids, domain=domain).logits
    cached = decode(looped, ids, cache, prefill, domain)
    assert reference.dtype == cached.dtype == torch.float32 and reference.shape == cached.shape
    delta = (cached - reference).abs()
    decoded = delta[:, prefill:]
    return {
        "context_len": length,
        "prefill_len": prefill,
        "batch": batch,
        "max_abs_delta_all": float(delta.max()),
        "max_abs_delta_prefill": float(delta[:, :prefill].max()) if prefill else None,
        "max_abs_delta_decode": float(decoded.max()),
        "mean_abs_delta_decode": float(decoded.mean()),
        "max_abs_reference_logit": float(reference.abs().max()),
        "argmax_agreement_decode": float(
            (cached[:, prefill:].argmax(-1) == reference[:, prefill:].argmax(-1)).float().mean()
        ),
        "kv_banks": cache.num_banks,
        "kv_bytes": cache.nbytes(),
    }


class OffByOnePositionCache(LoopedKVCache):
    """Negative control: a deliberately wrong RoPE position after the prefill."""

    def position_offset(self) -> int:
        return self.seq_len + 1 if self.seq_len else 0


def measure() -> dict:
    looped = build_model()
    result: dict = {"full": [], "terminal": []}
    for length, prefill in ((24, 16), (24, 0), (MIN_CONTEXT + 8, MIN_CONTEXT)):
        for mode in ("full", "terminal"):
            result[mode].append(compare(looped, length, prefill, LoopedKVCache(mode)))
    full, terminal = result["full"][-1], result["terminal"][-1]
    ratio = terminal["kv_bytes"] / full["kv_bytes"]
    control = compare(looped, 24, 16, OffByOnePositionCache("full"))
    equivalent = max(row["max_abs_delta_all"] for row in result["full"])
    checks = {
        "full_cache_equivalence": equivalent <= MAX_ABS_DELTA,
        "terminal_memory_ratio": full["context_len"] >= MIN_CONTEXT and ratio <= MAX_MEMORY_RATIO,
        "negative_control_fails_equivalence": control["max_abs_delta_all"] > MAX_ABS_DELTA,
    }
    return {
        "gate": "G0",
        "verdict": "MET" if all(checks.values()) else "NOT_MET",
        "checks": checks,
        "thresholds": {"max_abs_delta": MAX_ABS_DELTA, "min_context": MIN_CONTEXT, "max_memory_ratio": MAX_MEMORY_RATIO},
        "full_cache_max_abs_delta": equivalent,
        "terminal_memory_ratio": ratio,
        "kv_bytes": {"full": full["kv_bytes"], "terminal": terminal["kv_bytes"], "context_len": full["context_len"]},
        "full_mode": result["full"],
        "terminal_mode_reported_not_gated": result["terminal"],
        "negative_control_off_by_one_position": control,
    }


def sha256(path: str) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def main() -> None:
    torch.set_num_threads(2)
    receipt = {
        "experiment": "E_E7B0",
        "date": datetime.date.today().isoformat(),
        **measure(),
        "scope": [
            "CPU, fp32, randomly initialised tiny Qwen2 (hidden 32, vocab 128); no training, no GPU.",
            "Memory is retained KV tensor-storage bytes, not peak allocator use; G3 (E7b-1) is not tested.",
            "Terminal-mode deviation on random weights says nothing about a trained model (G1 is not tested).",
        ],
        "prereg_provenance": {
            "sha256_current_file": sha256(PREREG),
            "sha256_as_added_in_pr_1213_head_4fc95a5": "3fb541fe98214693734c1a28a64d957c698199c5d353a91350ada281d26f0359",
            "note": "PR #1219 later replaced a private repository reference in the body text (not an appended amendment).",
        },
        "source_sha256": {
            p: sha256(p)
            for p in ("src/hivemind/core/btm_upcycle.py", "scripts/e7b0_gate_g0.py", "tests/test_e7b0_looped_kv_cache.py")
        },
        "base_commit": subprocess.check_output(["git", "merge-base", "HEAD", "origin/main"], cwd=ROOT, text=True).strip(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "threads": torch.get_num_threads(),
        },
    }
    receipt["sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    out = ROOT / f"artifacts/experiments/E_E7B0_GATE_G0_{receipt['date']}.json"
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    print(out)


if __name__ == "__main__":
    main()
