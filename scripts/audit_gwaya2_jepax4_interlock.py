# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only self-audit CLI for the GWAYA^2 x JEPA-X^4 interlocked architecture."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from hivemind.jepa.gwaya2_jepax4_interlock import (  # noqa: E402
    ConvergenceGateInput,
    build_gwaya2_jepax4_manifest,
    evaluate_gwaya2_candidate_gate,
    plan_gwaya2_jepax4_interlock,
    verify_ortho_inj_ker_v0_leakage,
)


def run_cpu_interlock_audit(receipt_path: Path) -> dict[str, Any]:
    """Run deterministic CPU checks on GWAYA^2 x JEPA-X^4 and write a signed JSON receipt."""
    manifest = build_gwaya2_jepax4_manifest()

    # 1. Verify Part I math-vs-code OrthoInj guard and fail-closed Stage-0 behavior
    lean_plan = plan_gwaya2_jepax4_interlock(
        "Prove this Lean 4 theorem with mathlib and omega.",
        vram_free_mib=10_500,
    )
    sec_plan_locked = plan_gwaya2_jepax4_interlock(
        "Patch this C buffer overflow to pass ASan cleanly.",
        vram_free_mib=10_500,
    )
    unlocked_gate = ConvergenceGateInput(
        e17_good_views_status="MET",
        e7b_looped_kv_status="MET",
        gw_h1_h2_t4_status="MET",
        jx_h4_cpu_status="MET",
        hostile_ast_block_rate=1.0,
        vram_free_mib=10_500,
    )
    lean_plan_unlocked = plan_gwaya2_jepax4_interlock(
        "Prove this Lean 4 theorem with mathlib and omega.",
        vram_free_mib=10_500,
        gate_input=unlocked_gate,
    )
    sec_plan_unlocked = plan_gwaya2_jepax4_interlock(
        "Patch this C buffer overflow to pass ASan cleanly.",
        vram_free_mib=10_500,
        gate_input=unlocked_gate,
    )

    # 2. Verify Lean 4 Theorem 172 OrthoInj x ker(V_0) exact identity numerically
    rng = np.random.default_rng(20261220)
    v0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    h_in_ker = np.concatenate([[0.0], rng.standard_normal(7)])
    e_in_ker = np.concatenate([[0.0], rng.standard_normal(7)])
    e_outside = rng.standard_normal(8)
    thm172_in_ker = verify_ortho_inj_ker_v0_leakage(h_in_ker, e_in_ker, v0)
    thm172_leak = verify_ortho_inj_ker_v0_leakage(h_in_ker, e_outside, v0)

    # 3. Verify GWAYA^2 fail-closed candidate gate (clean vs TODO marker vs bare pass)
    clean_gate = evaluate_gwaya2_candidate_gate(
        "def square(x: int) -> int:\n    return x * x\n",
        "python",
        oracle_passed=True,
    )
    todo_gate = evaluate_gwaya2_candidate_gate(
        "def square(x: int) -> int:\n    # TODO: implement\n    return 0\n",
        "python",
        oracle_passed=True,
    )
    pass_gate = evaluate_gwaya2_candidate_gate(
        "def square(x: int) -> int:\n    pass\n",
        "python",
        oracle_passed=True,
    )

    all_checks_ok = (
        manifest["specialist_registry_count"] == 11
        and manifest["convergence_decision"]["interlock_mode"] == "STAGE0_SAFE_INTERLOCK"
        and not lean_plan.enable_prelude_ortho_inj
        and not sec_plan_locked.enable_prelude_ortho_inj
        and not lean_plan_unlocked.enable_prelude_ortho_inj
        and sec_plan_unlocked.enable_prelude_ortho_inj
        and thm172_in_ker["ortho_inj_exact"]
        and thm172_in_ker["thm172_identity_holds"]
        and thm172_in_ker["ker_v0_preserved"]
        and thm172_leak["thm172_identity_holds"]
        and clean_gate["accepted"]
        and not todo_gate["accepted"]
        and not pass_gate["accepted"]
    )

    receipt: dict[str, Any] = {
        "schema": "hivemind.gwaya2_jepax4_interlock.cpu_audit.v1",
        "device": "CPU_ONLY",
        "gcp_cost_usd": 0.0,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "all_cpu_invariants_passed": all_checks_ok,
        "manifest_sha256": manifest["manifest_sha256"],
        "interlock_mode_current": manifest["convergence_decision"]["interlock_mode"],
        "blocking_gates_current": manifest["convergence_decision"]["blocking_gates"],
        "hypothesis_status_counts": manifest["hypothesis_status_counts"],
        "plan_checks": {
            "lean4_stage0_ortho_inj": lean_plan.enable_prelude_ortho_inj,
            "lean4_stage1_ortho_inj_guarded": lean_plan_unlocked.enable_prelude_ortho_inj,
            "security_stage0_ortho_inj_locked": sec_plan_locked.enable_prelude_ortho_inj,
            "security_stage1_ortho_inj_enabled": sec_plan_unlocked.enable_prelude_ortho_inj,
            "lean4_tier_and_budget": {
                "tier": lean_plan.selected_tier_id,
                "k_samples": lean_plan.k_initial_diverse_samples,
                "max_repairs": lean_plan.max_repair_rounds,
            },
        },
        "theorem172_numeric_checks": {
            "in_ker_v0": thm172_in_ker,
            "with_non_ker_prelude": thm172_leak,
        },
        "candidate_gate_checks": {
            "clean_accepted": clean_gate["accepted"],
            "todo_marker_rejected": not todo_gate["accepted"],
            "bare_pass_rejected": not pass_gate["accepted"],
        },
    }
    blob = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(blob).hexdigest()

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CPU self-audit for GWAYA^2 x JEPA-X^4 interlock.")
    parser.add_argument(
        "--receipt",
        type=Path,
        default=REPO_ROOT / "artifacts" / "experiments" / "E_GWAYA2_JEPAX4_INTERLOCK_AUDIT_2026-12-20.json",
    )
    args = parser.parse_args(argv)
    receipt = run_cpu_interlock_audit(args.receipt.resolve())
    print(
        json.dumps(
            {
                "all_cpu_invariants_passed": receipt["all_cpu_invariants_passed"],
                "interlock_mode_current": receipt["interlock_mode_current"],
                "hypothesis_status_counts": receipt["hypothesis_status_counts"],
                "receipt": str(args.receipt),
            },
            indent=2,
        )
    )
    return 0 if receipt["all_cpu_invariants_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
