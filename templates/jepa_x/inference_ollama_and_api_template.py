#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-Dependency Reusable Inference Template for JEPA-X & JEPA-LeanLM.

Supports three production patterns out of the box (stdlib only, zero third-party deps):
  1. `ollama-raw`: Direct Ollama `/api/generate` in `raw: true` Lean 4 tactic-completion mode
     (CPU `num_gpu=0` or GPU with polite `keep_alive="2m"`).
  2. `openai-chat`: OpenAI-compatible `/v1/chat/completions` against local `:8094`,
     HiveMind OpenRouter, or a scale-to-zero GCP Cloud Run HTTPS endpoint.
  3. `repair-demo`: Full `HM-S36-01` 2-Turn Verifier-in-the-Loop cycle
     (`/v2/jepa-x/route` -> deterministic verifier diagnostic -> `/v2/jepa-x/repair-prompt`).
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any
import urllib.request


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_raw_lean4_prompt(signature: str) -> str:
    """Format a Lean 4 theorem signature for raw tactic completion (avoids chat prose drift)."""
    sig = signature.strip()
    if not sig:
        raise ValueError("signature must be non-empty")
    return (
        "Complete the following Lean 4 proof using only valid Lean 4 tactics (no sorry, no admit).\n\n"
        "```lean4\n"
        "import Mathlib\n\n"
        f"{sig} := by\n  "
    )


def call_ollama_raw_lean4(
    signature: str,
    *,
    ollama_url: str = "http://127.0.0.1:11434",
    model: str = "jepa-leanlm-7b:v3",
    num_gpu: int = 0,
    num_predict: int = 64,
    keep_alive: str = "2m",
) -> dict[str, Any]:
    """Call local Ollama `/api/generate` in strict `raw: true` Lean 4 tactic-completion mode."""
    return _post_json(
        f"{ollama_url.rstrip('/')}/api/generate",
        {
            "model": model,
            "prompt": build_raw_lean4_prompt(signature),
            "raw": True,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "temperature": 0.05,
                "num_gpu": int(num_gpu),
                "num_ctx": 2048,
                "num_predict": int(num_predict),
                "stop": ["```", "\n\ntheorem ", "\n\nlemma ", "\n#"],
            },
        },
    )


def call_openai_compatible_chat(
    prompt: str,
    *,
    api_base: str = "http://127.0.0.1:8094",
    model: str = "hivemind/jepa-x-swarm-v2",
    api_key: str | None = None,
    use_ollama: bool = True,
) -> dict[str, Any]:
    """Call `/v1/chat/completions` on local `:8094`, Cloud Run HTTPS, or HiveMind OpenRouter."""
    return _post_json(
        f"{api_base.rstrip('/')}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"use_ollama": bool(use_ollama), "prover_tier": "v2"},
        },
        api_key=api_key,
    )


def build_two_turn_repair_request(
    prompt: str,
    turn1_candidate: str,
    verifier_diagnostic: str,
    *,
    api_base: str = "http://127.0.0.1:8094",
    model: str = "hivemind/jepa-x-swarm-v2",
    api_key: str | None = None,
) -> dict[str, Any]:
    """Execute the HM-S36-01 2-turn verifier-in-the-loop routing + repair prompt call."""
    route = _post_json(
        f"{api_base.rstrip('/')}/v2/jepa-x/route",
        {"prompt": prompt},
        api_key=api_key,
    )
    repair = _post_json(
        f"{api_base.rstrip('/')}/v2/jepa-x/repair-prompt",
        {
            "prompt": prompt,
            "turn1_candidate": turn1_candidate,
            "verifier_diagnostic": verifier_diagnostic,
            "model": model,
        },
        api_key=api_key,
    )
    return {"route": route, "repair_prompt": repair}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["ollama-raw", "openai-chat", "repair-demo"], default="ollama-raw")
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--api-base", default=os.environ.get("HIVEMIND_API_BASE", "http://127.0.0.1:8094"))
    parser.add_argument("--model", default="jepa-leanlm-7b:v3")
    parser.add_argument("--num-gpu", type=int, default=0)
    parser.add_argument("--prompt", default="theorem nat_add_zero_eq (a b : Nat) (h : a = b) : a + 0 = b")
    args = parser.parse_args(argv)

    api_key = os.environ.get("HIVEMIND_API_KEY") or None
    if args.mode == "ollama-raw":
        out = call_ollama_raw_lean4(
            args.prompt,
            ollama_url=args.ollama_url,
            model=args.model,
            num_gpu=args.num_gpu,
        )
    elif args.mode == "openai-chat":
        out = call_openai_compatible_chat(
            args.prompt,
            api_base=args.api_base,
            model=args.model,
            api_key=api_key,
        )
    else:
        out = build_two_turn_repair_request(
            args.prompt,
            "rfl",
            "tactic 'rfl' failed: left-hand side 'a + 0' is not definitionally equal to 'b'",
            api_base=args.api_base,
            api_key=api_key,
        )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
