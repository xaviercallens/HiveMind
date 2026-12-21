#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Arm S / arm T building blocks shared by the gateway (``gwaya_lite.py``) and the end-to-end harness (``x4_gwaya_e2e_eval.py``).

* ``run_judge_a``  : GWAYA judge A (differential testing, ``gwaya_property_layer.differential_check``) on an accepted candidate:
                     up to EXTRA_DRAWS further samples from the same tier; the first that passes the visible test is the second candidate.
* ``Router``       : the JX-H4 routing head (CPU).  It never generates; it only names a registered specialist or the fallback.
* ``safe_route``   : ``Router.decide`` clamped to the 11-specialist registry (+ the plain-ladder fallback), never raises.

No import of ``gwaya_lite`` here (it imports this module lazily), so the same code runs under both entry points without a second module copy.
Importing this module sets no environment variable.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(HERE), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e15_data as data  # noqa: E402
import e15_gate as gate_mod  # noqa: E402
import gwaya_property_layer as layer  # noqa: E402
from hivemind.jepa.autoresearch_verify import OOD_FALLBACK_ADAPTER_ID  # noqa: E402

EXTRA_DRAWS, EXTRA_IDX = 3, 200  # same second-candidate rule as the GW-H1/H2 confirmation (sample indices 200-202)


def run_judge_a(chat: Callable[..., Dict[str, Any]], model: str, messages: Sequence[Dict[str, str]], user_text: str, visible_test: str, setup: str, code: str, *,
                ctx: int, num_predict: int, temperature: float, top_p: float, keep_alive: Any, seed_fn: Callable[[str, int], int],
                gate_timeout_s: int, gate_mem_mb: int) -> Dict[str, Any]:
    """Judge A on ``code`` (already accepted by the visible test).  Returns a_status / a_reason / extra_seconds / second_found."""
    out: Dict[str, Any] = {"a_status": layer.AUDITED, "a_reason": "not accepted by R", "extra_seconds": 0.0}
    second = None
    for j in range(EXTRA_DRAWS):
        opts = {"num_ctx": ctx, "seed": seed_fn(user_text, EXTRA_IDX + j), "num_predict": num_predict, "temperature": temperature, "top_p": top_p}
        res = chat(model, messages, opts, keep_alive)
        out["extra_seconds"] += (res["total_duration"] - res["load_duration"]) / 1e9
        cand = data.extract_code(res["text"]) or ""
        if cand and gate_mod.gate(cand, [visible_test], setup, gate_timeout_s, gate_mem_mb, True).accepted:
            second = cand
            break
    lr = layer.differential_check(code, second, user_text, visible_test, setup)
    out.update(a_status=lr.status, a_reason=lr.reason[:120], second_found=second is not None)
    return out


class Router:
    """JX-H4 candidate routing head (CPU).  ``decide`` returns adapter_id, confidence, margin, specialist."""

    def __init__(self) -> None:
        from hivemind.jepa.autoresearch_verify import train_compact_routing_head

        d = REPO_ROOT / "scripts" / "autoresearch_verify" / "jx_h4"
        spec = importlib.util.spec_from_file_location("x4e2e_jx_h4_screen", d / "run_jx_h4_cpu_screen.py")
        screen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(screen)
        spec2 = importlib.util.spec_from_file_location("x4e2e_jx_h4_policy", d / "routing_policy.py")
        pol = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(pol)
        self.policy_sha256 = hashlib.sha256((d / "routing_policy.py").read_bytes()).hexdigest()
        self.head = train_compact_routing_head(screen.TRAIN_EXAMPLES, config=pol.CANDIDATE_CONFIG)

    def decide(self, prompt: str) -> Dict[str, Any]:
        adapter, conf, margin, _ = self.head.predict(prompt)
        return {"adapter_id": adapter, "confidence": round(float(conf), 4), "margin": round(float(margin), 4), "specialist": adapter != OOD_FALLBACK_ADAPTER_ID}


def registry_domain(adapter_id: str) -> str:
    from hivemind.jepa.autoresearch_verify import JEPA_X_SPECIALIST_REGISTRY

    return JEPA_X_SPECIALIST_REGISTRY[adapter_id].domain if adapter_id in JEPA_X_SPECIALIST_REGISTRY else ""


def safe_route(router: Any, prompt: str) -> Dict[str, Any]:
    """``router.decide`` restricted to the registry.  Anything outside the 11 specialists, or any error, becomes the plain-ladder fallback.

    The route is information only: with no adapter served, generation is exactly the plain ladder (as arm T = arm S in the harness)."""
    from hivemind.jepa.autoresearch_verify import JEPA_X_SPECIALIST_REGISTRY

    fallback = {"adapter_id": OOD_FALLBACK_ADAPTER_ID, "confidence": 0.0, "margin": 0.0, "specialist": False, "domain": "", "served": False}
    try:
        r = dict(router.decide(prompt))
        aid = r.get("adapter_id")
        if aid in JEPA_X_SPECIALIST_REGISTRY:
            return {"adapter_id": aid, "confidence": r.get("confidence", 0.0), "margin": r.get("margin", 0.0), "specialist": True, "domain": registry_domain(aid), "served": False}
        if aid == OOD_FALLBACK_ADAPTER_ID:
            return dict(fallback, confidence=r.get("confidence", 0.0), margin=r.get("margin", 0.0))
        return dict(fallback, reason="router named an adapter outside the registry; plain ladder")
    except Exception as exc:  # noqa: BLE001  the router never decides a verdict; any fault falls back
        return dict(fallback, reason=f"router error ({type(exc).__name__}); plain ladder")
