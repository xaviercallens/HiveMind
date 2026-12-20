# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""G0 re-check (CPU, fp32) with the E7b-1 injection recipes of Amendment 2.

Re-runs the E7b-0 gate G0 checks of `scripts/e7b0_gate_g0.py` (same helpers, same thresholds,
same off-by-one-position negative control) on E7b-1 arm models: Arm A with `part2_full` OrthoInj
(Part II eq. 8) and Arm B with `part2_add` (eq. 7 / 24), all weights (incl. W, Delta, alpha)
perturbed away from init. `domain=None` everywhere (Amendment 1). Writes
artifacts/experiments/E_E7B1_G0_PART2_<date>.json.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONPATH=src python scripts/e7b1_gate_g0_part2.py
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import importlib.util
import json
import platform
from pathlib import Path

import torch
import transformers

from hivemind.core import e7b1_harness as H
from hivemind.core.btm_upcycle import LoopedKVCache

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e7b0_gate_g0", ROOT / "scripts" / "e7b0_gate_g0.py")
G0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G0)

CFG = dataclasses.replace(
    H.SMOKE_PROFILE,
    model=H.ModelConfig(vocab_size=G0.VOCAB, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                        num_key_value_heads=2, max_position_embeddings=4096),
)


def build(arm: str, seed: int = 7) -> H.E7bLoopedLM:
    model = H.build_arm_model(arm, CFG, seed).train(False)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=gen))
    return model


def measure_arm(arm: str) -> dict:
    looped = build(arm)
    result: dict = {"full": [], "terminal": []}
    for length, prefill, batch in ((24, 16, 1), (24, 0, 1), (24, 16, 2), (G0.MIN_CONTEXT + 8, G0.MIN_CONTEXT, 1)):
        for mode in ("full", "terminal"):
            result[mode].append(G0.compare(looped, length, prefill, LoopedKVCache(mode), batch=batch, domain=None))
    full, terminal = result["full"][-1], result["terminal"][-1]
    ratio = terminal["kv_bytes"] / full["kv_bytes"]
    control = G0.compare(looped, 24, 16, G0.OffByOnePositionCache("full"), domain=None)
    equivalent = max(row["max_abs_delta_all"] for row in result["full"])
    checks = {
        "full_cache_equivalence": equivalent <= G0.MAX_ABS_DELTA,
        "terminal_memory_ratio": full["context_len"] >= G0.MIN_CONTEXT and ratio <= G0.MAX_MEMORY_RATIO,
        "negative_control_fails_equivalence": control["max_abs_delta_all"] > G0.MAX_ABS_DELTA,
    }
    return {
        "arm": arm, "injection_recipe": looped.injection_recipe, "input_injection": looped.input_injection,
        "verdict": "MET" if all(checks.values()) else "NOT_MET", "checks": checks,
        "full_cache_max_abs_delta": equivalent, "terminal_memory_ratio": ratio,
        "kv_bytes": {"full": full["kv_bytes"], "terminal": terminal["kv_bytes"], "context_len": full["context_len"],
                     "banks_full": full["kv_banks"], "banks_terminal": terminal["kv_banks"]},
        "full_mode": result["full"], "terminal_mode_reported_not_gated": result["terminal"],
        "negative_control_off_by_one_position": control,
    }


def measure() -> dict:
    arms = {arm: measure_arm(arm) for arm in ("A", "B")}
    return {"gate": "G0", "verdict": "MET" if all(a["verdict"] == "MET" for a in arms.values()) else "NOT_MET",
            "thresholds": {"max_abs_delta": G0.MAX_ABS_DELTA, "min_context": G0.MIN_CONTEXT,
                           "max_memory_ratio": G0.MAX_MEMORY_RATIO}, "arms": arms}


def sha256(path: str) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def main() -> None:
    torch.set_num_threads(2)
    receipt = {
        "experiment": "E_E7B1_G0_PART2",
        "date": datetime.date.today().isoformat(),
        **measure(),
        "scope": [
            "CPU, fp32, tiny Qwen2 (hidden 32, vocab 128), weights perturbed from init; no training, no GPU.",
            "Same checks and thresholds as scripts/e7b0_gate_g0.py, on E7b-1 arm models (Amendment 2 recipes).",
            "Memory is retained KV tensor-storage bytes, not GPU allocator use (G3 is not tested here).",
        ],
        "source_sha256": {p: sha256(p) for p in ("src/hivemind/core/btm_upcycle.py", "src/hivemind/core/e7b1_harness.py",
                                                 "scripts/e7b0_gate_g0.py", "scripts/e7b1_gate_g0_part2.py")},
        "prereg_sha256": sha256(H.PREREG_RELPATH),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "threads": torch.get_num_threads()},
    }
    receipt["sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    out = ROOT / f"artifacts/experiments/E_E7B1_G0_PART2_{receipt['date']}.json"
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("verdict",)} | {a: {k: v[k] for k in (
        "verdict", "full_cache_max_abs_delta", "terminal_memory_ratio", "kv_bytes")} for a, v in receipt["arms"].items()},
        indent=2))
    print(out)


if __name__ == "__main__":
    main()
