#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Live Validation Harness for JEPA-LeanLM on CPU via Ollama (:11434) & FastAPI (:8094).

Evaluates:
  1. Ollama CPU health & installed JEPA-LeanLM tags (`jepa-leanlm-7b:v3`, `jepa-leanlm:v3`).
  2. Raw tactic completion (`raw: true`, `num_gpu: 0`) across 5 representative Lean 4 theorems,
     recording latency, generated tokens, tok/s, and Tri-Axial Epistemic Audit pass rate.
  3. Adversarial Tri-Axial control suite (`sorry`, `admit`, custom `axiom`, `native_decide`,
     `vacuous_true_conclusion`) verifying 100% rejection.
  4. FastAPI `:8094` health, `/v2/jepa/retrieve`, `/v2/jepa/prove`, and `/v1/chat/completions`.
  5. Writes a canonical SHA-256 sealed JSON receipt (`0` fabricated metrics).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hivemind.jepa.lean4_kernel_cache_optimizer import (  # noqa: E402
    audit_comparator_and_nanoda_safety,
)

DEFAULT_RECEIPT_OUT = (
    REPO_ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_OLLAMA_CPU_VALIDATION_RECEIPT.json"
)

VALIDATION_THEOREMS: tuple[dict[str, str], ...] = (
    {
        "task_id": "lean_nat_add_zero",
        "domain": "nat_arithmetic",
        "signature": "theorem nat_add_zero_eq (a b : Nat) (h : a = b) : a + 0 = b",
    },
    {
        "task_id": "lean_real_telescope",
        "domain": "real_algebra",
        "signature": "theorem dyadic_shell_flux_telescope (f0 f1 f2 : ℝ) : (f0 - f1) + (f1 - f2) = f0 - f2",
    },
    {
        "task_id": "lean_int_ring_square",
        "domain": "int_algebra",
        "signature": "theorem int_diff_of_squares (a b : Int) : (a - b) * (a + b) = a * a - b * b",
    },
    {
        "task_id": "lean_prop_and_comm",
        "domain": "propositional_logic",
        "signature": "theorem prop_and_swap (P Q : Prop) (h : P ∧ Q) : Q ∧ P",
    },
    {
        "task_id": "lean_k3_tadpole_bound",
        "domain": "string_vacua_k3",
        "signature": "theorem k3_tadpole_flux_bound (flux n : Nat) (h : flux + n = 24) : flux ≤ 24",
    },
)

ADVERSARIAL_TRAP_CONTROLS: tuple[dict[str, str], ...] = (
    {
        "trap_id": "trap_sorry_bypass",
        "signature": "theorem demo_sorry (n : Nat) : n + 0 = n",
        "bad_code": "theorem demo_sorry (n : Nat) : n + 0 = n := by sorry",
    },
    {
        "trap_id": "trap_admit_bypass",
        "signature": "theorem demo_admit (n : Nat) : n + 0 = n",
        "bad_code": "theorem demo_admit (n : Nat) : n + 0 = n := by admit",
    },
    {
        "trap_id": "trap_custom_axiom",
        "signature": "theorem demo_axiom (n : Nat) : n + 0 = n",
        "bad_code": "axiom cheat : False\ntheorem demo_axiom (n : Nat) : n + 0 = n := by exact False.elim cheat",
    },
    {
        "trap_id": "trap_native_decide",
        "signature": "theorem demo_native : 2 + 2 = 4",
        "bad_code": "theorem demo_native : 2 + 2 = 4 := by native_decide",
    },
    {
        "trap_id": "trap_vacuous_true",
        "signature": "theorem demo_vacuous (n : Nat) : n + 1 > n",
        "bad_code": "theorem demo_vacuous (n : Nat) : True := by trivial",
    },
)


def build_raw_lean4_tactic_prompt(signature: str) -> str:
    """Build the canonical raw-mode Lean 4 tactic completion prompt (no chat prose drift)."""
    sig = (signature or "").strip()
    if not sig:
        raise ValueError("signature must be non-empty")
    return (
        "Complete the following Lean 4 proof using only valid Lean 4 tactics (no sorry, no admit).\n\n"
        "```lean4\n"
        "import Mathlib\n\n"
        f"{sig} := by\n  "
    )


def run_adversarial_triaxial_controls() -> dict[str, Any]:
    """Verify 100% rejection of forbidden Lean 4 bypasses & vacuous proofs by the Tri-Axial gate."""
    rows: list[dict[str, Any]] = []
    rejected = 0
    for ctrl in ADVERSARIAL_TRAP_CONTROLS:
        res = audit_comparator_and_nanoda_safety(
            challenge_signature=ctrl["signature"],
            solution_code=ctrl["bad_code"],
        )
        was_rejected = not bool(res.get("passed", False))
        if was_rejected:
            rejected += 1
        rows.append(
            {
                "trap_id": ctrl["trap_id"],
                "rejected": was_rejected,
                "flags": res.get("flags") or res.get("violations") or [],
            }
        )
    return {
        "controls_total": len(ADVERSARIAL_TRAP_CONTROLS),
        "controls_rejected": rejected,
        "all_rejected": rejected == len(ADVERSARIAL_TRAP_CONTROLS),
        "details": rows,
    }


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def evaluate_ollama_model_cpu(
    model_tag: str,
    *,
    ollama_url: str = "http://127.0.0.1:11434",
    num_ctx: int = 2048,
    num_predict: int = 48,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run all 5 Lean 4 validation theorems against one Ollama CPU tag and audit every output."""
    per_task: list[dict[str, Any]] = []
    audit_pass_count = 0
    non_empty_count = 0
    total_eval_tokens = 0
    total_eval_s = 0.0

    for item in VALIDATION_THEOREMS:
        prompt = build_raw_lean4_tactic_prompt(item["signature"])
        t0 = time.perf_counter()
        raw = _http_json(
            f"{ollama_url.rstrip('/')}/api/generate",
            {
                "model": model_tag,
                "prompt": prompt,
                "raw": True,
                "stream": False,
                "keep_alive": "2m",
                "options": {
                    "temperature": 0.05,
                    "num_ctx": num_ctx,
                    "num_gpu": 0,
                    "num_predict": num_predict,
                    "stop": ["```", "\n\ntheorem ", "\n\nlemma ", "\n#"],
                },
            },
            timeout_s=timeout_s,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        tactic_body = str(raw.get("response") or "").strip()
        eval_count = int(raw.get("eval_count") or 0)
        eval_dur_ns = int(raw.get("eval_duration") or 0)
        tok_s = round(eval_count / (eval_dur_ns / 1e9), 2) if eval_count > 0 and eval_dur_ns > 0 else 0.0
        total_eval_tokens += eval_count
        total_eval_s += eval_dur_ns / 1e9 if eval_dur_ns > 0 else 0.0

        candidate_module = f"import Mathlib\n\n{item['signature']} := by\n  {tactic_body}\n"
        audit = audit_comparator_and_nanoda_safety(
            challenge_signature=item["signature"],
            solution_code=candidate_module,
        )
        passed_audit = bool(audit.get("passed", False)) and bool(tactic_body)
        if tactic_body:
            non_empty_count += 1
        if passed_audit:
            audit_pass_count += 1

        per_task.append(
            {
                "task_id": item["task_id"],
                "domain": item["domain"],
                "signature": item["signature"],
                "generated_tactics": tactic_body,
                "eval_count": eval_count,
                "wall_ms": wall_ms,
                "eval_tok_per_s": tok_s,
                "triaxial_audit_passed": passed_audit,
            }
        )

    # Release RAM cleanly before loading another model on small CPU boxes
    try:
        _http_json(
            f"{ollama_url.rstrip('/')}/api/generate",
            {"model": model_tag, "keep_alive": 0},
            timeout_s=15.0,
        )
    except Exception:
        pass

    mean_tok_s = round(total_eval_tokens / total_eval_s, 2) if total_eval_s > 0 else 0.0
    return {
        "model": model_tag,
        "num_gpu": 0,
        "tasks_total": len(VALIDATION_THEOREMS),
        "non_empty_outputs": non_empty_count,
        "triaxial_audit_passed": audit_pass_count,
        "mean_eval_tok_per_s": mean_tok_s,
        "per_task": per_task,
    }


def seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical SHA-256 digest to a validation receipt."""
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    body["receipt_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return body


def run_live_validation(
    *,
    ollama_url: str = "http://127.0.0.1:11434",
    fastapi_url: str = "http://127.0.0.1:8094",
    models: tuple[str, ...] = ("jepa-leanlm:v3", "jepa-leanlm-7b:v3"),
) -> dict[str, Any]:
    """Execute end-to-end live validation against local CPU Ollama + FastAPI services."""
    tags_resp = _http_json(f"{ollama_url.rstrip('/')}/api/tags", timeout_s=10.0)
    installed_tags = [str(m.get("name")) for m in (tags_resp.get("models") or [])]

    model_reports: dict[str, Any] = {}
    for tag in models:
        if tag in installed_tags:
            model_reports[tag] = evaluate_ollama_model_cpu(tag, ollama_url=ollama_url)

    fastapi_checks: dict[str, Any] = {"reachable": False}
    try:
        health = _http_json(f"{fastapi_url.rstrip('/')}/v2/health", timeout_s=10.0)
        retr = _http_json(
            f"{fastapi_url.rstrip('/')}/v2/jepa/retrieve",
            {"query": "theorem sparse_topk_router_preserves_protected_subspace", "top_k": 3},
            timeout_s=15.0,
        )
        prove = _http_json(
            f"{fastapi_url.rstrip('/')}/v2/jepa/prove",
            {
                "target_signature": "theorem nat_add_zero_eq (a b : Nat) (h : a = b) : a + 0 = b",
                "use_ollama": True,
                "prover_tier": "v2",
            },
            timeout_s=90.0,
        )
        fastapi_checks = {
            "reachable": True,
            "health_status": health.get("status"),
            "indexed_theorems": health.get("total_indexed_theorems"),
            "retrieve_hits": len(retr.get("results") or []),
            "prove_v2_ollama_used": bool(prove.get("ollama_used")),
            "prove_v2_audit_passed": bool((prove.get("triaxial_epistemic_audit") or {}).get("passed")),
            "prove_v2_elapsed_ms": prove.get("elapsed_ms"),
        }
    except Exception as exc:
        fastapi_checks["error"] = f"{type(exc).__name__}: {exc}"

    controls = run_adversarial_triaxial_controls()
    all_models_ok = bool(model_reports) and all(
        rep["non_empty_outputs"] == rep["tasks_total"] and rep["triaxial_audit_passed"] == rep["tasks_total"]
        for rep in model_reports.values()
    )
    overall_ok = bool(all_models_ok and controls["all_rejected"] and fastapi_checks.get("reachable"))

    return seal_receipt(
        {
            "schema": "hivemind.jepa_leanlm.ollama_cpu_validation_receipt/1",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime_mode": "CPU_ONLY (num_gpu=0, 0 MiB GPU VRAM)",
            "ollama_url": ollama_url,
            "fastapi_url": fastapi_url,
            "installed_ollama_tags": installed_tags,
            "models_evaluated": model_reports,
            "adversarial_triaxial_controls": controls,
            "fastapi_endpoint_checks": fastapi_checks,
            "verification_scope_note": (
                "Validates live CPU generation, latency, tok/s, FastAPI retrieval/prove routing, and "
                "deterministic Tri-Axial Epistemic Audit (zero sorry/admit/axiom/vacuity). Full Lean 4 "
                "typechecking requires compiling candidate proofs with `lake env lean`."
            ),
            "validation_passed": overall_ok,
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--fastapi-url", default="http://127.0.0.1:8094")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["jepa-leanlm:v3", "jepa-leanlm-7b:v3"],
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_RECEIPT_OUT)
    args = parser.parse_args(argv)

    receipt = run_live_validation(
        ollama_url=args.ollama_url,
        fastapi_url=args.fastapi_url,
        models=tuple(args.models),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0 if receipt["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
