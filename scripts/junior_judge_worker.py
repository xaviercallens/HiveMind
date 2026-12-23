#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X^2 DPO v4 judge worker: one NF4 base, one LoRA adapter per domain, JSON lines on stdin/stdout.

Run only as a subprocess of ``hivemind.jepa.junior_companion_backends.JudgeProcess`` (the transformers/NF4 venv,
``HF_HUB_OFFLINE=1``). It loads exactly the evaluated artefact: ``Qwen/Qwen2.5-Coder-7B-Instruct`` in NF4
(double quant, fp16 compute), ``PeftModel.from_pretrained`` with the registered adapter, dropout off, and scores with
``heldout_adapter_gate.completion_mean_logp(..., max_len=1024, refuse_truncation=True)``, the scorer of the held-out
and inner-val receipts. Exiting the process frees its CUDA context.

Protocol: first line out ``{"event": "loaded", ...}``; then one answer line per request line:
  {"op": "score", "domain": d, "prompt": p, "code": c, "cap_tokens": 512|null} -> {"ok": true, "score", "n_tokens", "s"}
                                                                                or {"ok": false, "reason", "n_tokens"}
  {"op": "tokens", "text": t} -> {"ok": true, "n_tokens"}
  {"op": "stats"} -> torch peak/current allocated and reserved MiB (process-internal; the parent polls nvidia-smi)
  {"op": "quit"} -> exits 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", action="append", required=True, help="domain=adapter_dir (repeat)")
    ap.add_argument("--max-len", type=int, default=1024)
    args = ap.parse_args(argv)
    adapters = dict(a.split("=", 1) for a in args.adapter)
    t0 = time.monotonic()
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        from hivemind.jepa.heldout_adapter_gate import completion_mean_logp

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available: the judge is only evaluated on NF4 / CUDA")
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                                 bnb_4bit_use_double_quant=True)
        tok = AutoTokenizer.from_pretrained(args.base)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb, torch_dtype=torch.float16, device_map="auto")
        doms = sorted(adapters)
        model = PeftModel.from_pretrained(base, adapters[doms[0]], adapter_name=doms[0])
        for d in doms[1:]:
            model.load_adapter(adapters[d], adapter_name=d)
        model.train(False)  # dropout off
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001  reported to the parent, then exit non-zero
        emit({"event": "error", "error": f"load: {type(exc).__name__}: {exc}"})
        return 3
    mib = 1024 * 1024
    emit({"event": "loaded", "load_s": round(time.monotonic() - t0, 3), "domains": doms, "adapters": adapters,
          "torch_allocated_mib": round(torch.cuda.memory_allocated() / mib, 1),
          "torch_reserved_mib": round(torch.cuda.memory_reserved() / mib, 1),
          "versions": {"torch": torch.__version__, "python": sys.version.split()[0]}})
    torch.cuda.reset_peak_memory_stats()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            op = req.get("op")
            if op == "quit":
                emit({"ok": True, "bye": True})
                return 0
            if op == "stats":
                emit({"ok": True, "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / mib, 1),
                      "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / mib, 1),
                      "torch_allocated_mib": round(torch.cuda.memory_allocated() / mib, 1),
                      "torch_reserved_mib": round(torch.cuda.memory_reserved() / mib, 1)})
                continue
            if op == "tokens":
                emit({"ok": True, "n_tokens": len(tok(req["text"])["input_ids"])})
                continue
            if op != "score":
                emit({"ok": False, "reason": f"unknown op {op!r}"})
                continue
            dom = req["domain"]
            if dom not in adapters:
                emit({"ok": False, "reason": f"no adapter for {dom!r}"})
                continue
            n_tokens = len(tok(req["prompt"] + req["code"])["input_ids"])
            cap = req.get("cap_tokens")
            if cap is not None and n_tokens > int(cap):
                emit({"ok": False, "reason": f"too_long: {n_tokens} > {cap} tokens", "n_tokens": n_tokens})
                continue
            if n_tokens > args.max_len:
                emit({"ok": False, "reason": f"too_long: {n_tokens} > max_len {args.max_len}", "n_tokens": n_tokens})
                continue
            model.set_adapter(dom)
            t1 = time.monotonic()
            with torch.no_grad():
                lp = completion_mean_logp(model, tok, req["prompt"], req["code"], max_len=args.max_len, refuse_truncation=True)
            score = float(lp.item())
            torch.cuda.synchronize()
            emit({"ok": True, "score": score, "n_tokens": n_tokens, "s": round(time.monotonic() - t1, 4)})
        except Exception as exc:  # noqa: BLE001
            emit({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
            return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
