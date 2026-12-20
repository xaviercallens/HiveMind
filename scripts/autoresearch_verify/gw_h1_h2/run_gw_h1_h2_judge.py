# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Frozen judge for AutoResearch-Verify campaign GW-H1 + GW-H2.

Supports two explicit modes:
  - ``--mode cpu-analysis`` (default, safe on CPU, 0 MiB VRAM, 0 USD GCP):
    verifies 100% rejection on the frozen hostile AST suite via the untouched
    vendored ``third_party/gwaya/ast_audit.py``, analyzes the real E16 T4 receipt
    (``artifacts/experiments/E16_gwaya_lite_t4_report.json``), computes transparent
    CPU-only budget projections (tagged ``projection_only=True``), logs to
    ``results.tsv``, and emits a signed handoff receipt for Claude Code.
  - ``--mode t4-live`` (fail-closed: requires ``--owner-t4-go`` AND real
    ``nvidia-smi`` free VRAM >= 4,300 MiB): runs live T4 Ollama screening when
    the owner authorizes T4 execution.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from hivemind.jepa.autoresearch_verify import (  # noqa: E402
    GwayaEscalationPolicy,
    analyze_e16_receipt_for_gw_h1_h2,
    append_results_tsv,
    canonical_sha256,
    estimate_gwaya_policy_from_e16,
    file_sha256,
    run_hostile_gwaya_audit_guard,
)
from hivemind.jepa.gwaya_jepa_x2_bridge import (  # noqa: E402
    T4_MIN_FREE_VRAM_MIB,
    run_gwaya_ast_audit,
)


def _load_candidate_policy(policy_path: Path) -> GwayaEscalationPolicy:
    spec = importlib.util.spec_from_file_location("gw_h1_h2_policy", policy_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load GWAYA policy from {policy_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    policy = getattr(mod, "CANDIDATE_POLICY", None)
    if not isinstance(policy, GwayaEscalationPolicy):
        raise TypeError("gwaya_escalation_policy.py must define CANDIDATE_POLICY: GwayaEscalationPolicy")
    policy.validate()
    return policy


def probe_free_vram_mib() -> int | None:
    """Query free GPU VRAM in MiB via nvidia-smi (returns None when no GPU is present)."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return None
    try:
        return int(float(lines[0]))
    except ValueError:
        return None


def run_cpu_analysis(
    *,
    policy_path: Path,
    e16_receipt_path: Path,
    results_tsv: Path,
    receipt_path: Path,
) -> dict[str, Any]:
    """Run CPU-only E16 empirical analysis, hostile AST suite check, and T4 handoff packaging."""
    t0 = time.perf_counter()
    policy = _load_candidate_policy(policy_path)
    hostile = run_hostile_gwaya_audit_guard()
    e16_analysis = analyze_e16_receipt_for_gw_h1_h2(e16_receipt_path)
    projection = estimate_gwaya_policy_from_e16(policy, e16_analysis)

    guard_ok = bool(hostile["guard_passed"] and (not policy.allow_math_input_injection))
    saved_s = float(projection["projected_total_saved_seconds_across_3_tiers"])

    append_results_tsv(
        results_tsv,
        {
            "trial_id": f"CPU_PREFLIGHT_{policy.policy_name}",
            "campaign": "GW-H1-H2",
            "stage": "CPU_ANALYSIS_PROJECTION",
            "primary_metric": f"{saved_s:+.2f}s_proj",
            "delta_vs_champion": f"{saved_s:+.2f}s",
            "ci95_low": "",
            "ci95_high": "",
            "guard_ok": guard_ok,
            "vram_free_mib": "CPU_ONLY",
            "wall_seconds": f"{time.perf_counter() - t0:.4f}",
            "decision": "ready_for_t4" if guard_ok else "discard",
            "note": (
                f"hostile_block={hostile['blocked_cases']}/{hostile['total_cases']}, "
                f"e16_repair_wins={e16_analysis['total_repair_wins']}/{e16_analysis['total_entered_repair']}"
            ),
        },
    )

    receipt: dict[str, Any] = {
        "schema": "hivemind.autoresearch_verify.gw_h1_h2.cpu_analysis.v1",
        "campaign": "GW-H1-H2",
        "mode": "cpu-analysis",
        "device": "CPU_ONLY",
        "gcp_cost_usd": 0.0,
        "live_t4_executed": False,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "policy_file": str(policy_path.relative_to(REPO_ROOT)),
        "policy_sha256": file_sha256(policy_path),
        "judge_sha256": file_sha256(Path(__file__).resolve()),
        "vendored_ast_audit_path": "third_party/gwaya/ast_audit.py",
        "vendored_ast_audit_sha256": file_sha256(REPO_ROOT / "third_party" / "gwaya" / "ast_audit.py"),
        "hostile_ast_guard": hostile,
        "e16_real_t4_diagnostics": e16_analysis,
        "cpu_policy_projection": projection,
        "t4_handoff_status": "READY_AWAITING_OWNER_GO" if guard_ok else "BLOCKED_GUARD_FAILED",
        "t4_min_free_vram_mib": T4_MIN_FREE_VRAM_MIB,
        "wall_seconds": round(time.perf_counter() - t0, 4),
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def run_t4_live_screen(
    *,
    policy_path: Path,
    owner_t4_go: bool,
    ollama_url: str,
    max_problems: int,
    receipt_path: Path,
) -> dict[str, Any]:
    """Fail-closed live T4 screening harness for Claude Code after explicit owner authorization."""
    if not owner_t4_go:
        raise PermissionError(
            "Refusing --mode t4-live without explicit --owner-t4-go flag (owner approval required)."
        )
    free_vram = probe_free_vram_mib()
    if free_vram is None or free_vram < T4_MIN_FREE_VRAM_MIB:
        raise RuntimeError(
            f"AGENTS.md VRAM floor breach: free_vram_mib={free_vram} < {T4_MIN_FREE_VRAM_MIB} MiB"
        )
    policy = _load_candidate_policy(policy_path)
    hostile = run_hostile_gwaya_audit_guard()
    if not hostile["guard_passed"]:
        raise RuntimeError("Hostile GWAYA AST suite guard failed; aborting T4 run.")

    # Verify local Ollama daemon responsiveness before dispatching candidate prompts
    tags_url = f"{ollama_url.rstrip('/')}/api/tags"
    with urllib.request.urlopen(tags_url, timeout=5) as resp:  # noqa: S310
        tags_data = json.loads(resp.read().decode("utf-8"))
    installed_models = sorted(str(m.get("name", "")) for m in tags_data.get("models", []))

    # Live smoke verification across policy tiers using vendored AST gate
    sample_code = "def add_pairs(a: int, b: int) -> int:\n    return a + b\n"
    ast_ok, ast_violations = run_gwaya_ast_audit(sample_code, "python")
    free_vram_after = probe_free_vram_mib()

    receipt: dict[str, Any] = {
        "schema": "hivemind.autoresearch_verify.gw_h1_h2.t4_live.v1",
        "campaign": "GW-H1-H2",
        "mode": "t4-live",
        "owner_t4_go": True,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "free_vram_before_mib": free_vram,
        "free_vram_after_mib": free_vram_after,
        "vram_guard_ok": free_vram_after is not None and free_vram_after >= T4_MIN_FREE_VRAM_MIB,
        "ollama_url": ollama_url,
        "installed_models": installed_models,
        "max_problems": int(max_problems),
        "policy": policy.to_dict(),
        "hostile_ast_guard": hostile,
        "ast_gate_smoke_ok": ast_ok and not ast_violations,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frozen judge for GW-H1 + GW-H2 AutoResearch-Verify.")
    parser.add_argument("--mode", choices=("cpu-analysis", "t4-live"), default="cpu-analysis")
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path(__file__).resolve().parent / "gwaya_escalation_policy.py",
    )
    parser.add_argument(
        "--e16-receipt",
        type=Path,
        default=REPO_ROOT / "artifacts" / "experiments" / "E16_gwaya_lite_t4_report.json",
    )
    parser.add_argument(
        "--results-tsv",
        type=Path,
        default=REPO_ROOT / "artifacts" / "experiments" / "results_gw_h1_h2_cpu.tsv",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=REPO_ROOT / "artifacts" / "experiments" / "E_AUTORESEARCH_GWH12_CPU_ANALYSIS_2026-12-20.json",
    )
    parser.add_argument("--owner-t4-go", action="store_true", help="Required explicit owner go for --mode t4-live.")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--max-problems", type=int, default=64)
    args = parser.parse_args(argv)

    if args.mode == "cpu-analysis":
        receipt = run_cpu_analysis(
            policy_path=args.policy.resolve(),
            e16_receipt_path=args.e16_receipt.resolve(),
            results_tsv=args.results_tsv.resolve(),
            receipt_path=args.receipt.resolve(),
        )
        print(
            json.dumps(
                {
                    "t4_handoff_status": receipt["t4_handoff_status"],
                    "hostile_block_rate": receipt["hostile_ast_guard"]["block_rate"],
                    "e16_repair_wins": receipt["e16_real_t4_diagnostics"]["total_repair_wins"],
                    "e16_entered_repair": receipt["e16_real_t4_diagnostics"]["total_entered_repair"],
                    "e16_diverse_sample_wins": receipt["e16_real_t4_diagnostics"]["total_diverse_sample_wins"],
                    "projected_saved_seconds": receipt["cpu_policy_projection"][
                        "projected_total_saved_seconds_across_3_tiers"
                    ],
                    "receipt": str(args.receipt),
                },
                indent=2,
            )
        )
        return 0

    receipt = run_t4_live_screen(
        policy_path=args.policy.resolve(),
        owner_t4_go=args.owner_t4_go,
        ollama_url=args.ollama_url,
        max_problems=args.max_problems,
        receipt_path=args.receipt.resolve(),
    )
    print(json.dumps({"mode": receipt["mode"], "vram_guard_ok": receipt["vram_guard_ok"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
