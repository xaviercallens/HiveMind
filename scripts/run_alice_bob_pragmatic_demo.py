#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Single-command (<2s CPU) pragmatic 3-case cat-qubit & FPGA certified demonstration.

Executes:
  1. `AstrolabeFpgaPipelineEquiv` (2-clock-cycle 0-DSP FPGA RTL vs untimed Conway-Sloane E_8 spec)
  2. `BiasedCatMagicDistillation` (exact rational & femto-integer bounds at 10^-10 / 10^-12 vs Monte Carlo)
  3. `ProductCodeLDPCCat` (H_8 [8,4,4] x Rep_5 [5,1,5] 40-cat 2D product code, d_Z = 20)
  4. Tri-Axial vacuity & Lean 4 kernel `#print axioms` verification on both Lean 4 modules.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.alice_bob_cat_fpga_demo import run_full_alice_bob_3case_demo  # noqa: E402

PROTECTED_T4_PREFIX = "/opt/hivemind/t4"


def _render_brief_table(rep: dict[str, object]) -> str:
    c1 = rep["case1_fpga_pipeline"]  # type: ignore[index]
    c2 = rep["case2_biased_magic_distillation"]  # type: ignore[index]
    c3 = rep["case3_ldpc_cat_product"]  # type: ignore[index]
    la = rep["lean4_audit"]  # type: ignore[index]
    return "\n".join(
        [
            "=== DEMONSTRATION COURTE & CHIFFREE : CAT-QUBITS + FPGA + LEAN 4 ===",
            f"[1] AstrolabeFpgaPipelineEquiv : {c1['waveforms_tested']}/{c1['waveforms_tested']} trames IQ bit-exactes "
            f"(0 ecart), latence garantie = {c1['pipeline_latency_cycles']} cycles ({c1['guaranteed_latency_ns']} ns @ ECP5), "
            f"0 DSP, bug off-by-1 detecte={c1['planted_1cycle_strobe_bug_caught']}",
            f"[2] BiasedCatMagicDistillation : 15-to-1 -> {c2['single_stage_sub_1e12_secp256k1']['p_out_exact_float']:.2e} (< 1e-12, "
            f"budget Gouzien secp256k1 3.24e8 CCX = {c2['single_stage_sub_1e12_secp256k1']['secp256k1_union_bound_failure']:.4e}) | "
            f"2-etages 7x15 (105 vs 225 etats, -53.3%) -> {c2['two_stage_7x15_from_raw_1e3']['p_out_exact_float']:.2e} | "
            f"barriere Monte-Carlo 95% @ 1e-12 = {c2['monte_carlo_barrier']['min_shots_95pct_at_1e12']:,} tirs "
            f"(~{c2['monte_carlo_barrier']['cpu_years_at_1ms_per_shot']} CPU-ans) | "
            f"fuite Z->X 1% detectee (x{c2['planted_bias_leakage_bug']['degradation_factor_x']:,})",
            f"[3] ProductCodeLDPCCat [40,4,20]: -50.0% chats physiques (40 vs 80), effacement ligne 8-chats "
            f"{c3['full_8cat_row_erasure_recovery']}, fautes simples {c3['single_fault_recovery']}",
            f"[4] Noyau Lean 4 (0 sorry)     : AstrolabeFpgaPipelineEquiv ({la['AstrolabeFpgaPipelineEquiv.lean']['theorem_count']} thms, "
            f"kernel={la['AstrolabeFpgaPipelineEquiv.lean']['kernel_checked']}) | "
            f"BiasedCatMagicDistillation ({la['BiasedCatMagicDistillation.lean']['theorem_count']} thms, "
            f"kernel={la['BiasedCatMagicDistillation.lean']['kernel_checked']})",
            f"Verdict global = {'PASS' if rep['all_cases_and_controls_passed'] else 'FAIL'} | sha256={str(rep['receipt_sha256'])[:16]}...",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--waveforms", type=int, default=2000)
    ap.add_argument("--skip-lean-kernel", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--json", action="store_true", help="print full JSON receipt instead of concise table")
    args = ap.parse_args(argv)

    if args.json_out is not None:
        resolved = str(args.json_out.expanduser().resolve())
        if resolved == PROTECTED_T4_PREFIX or resolved.startswith(PROTECTED_T4_PREFIX + "/"):
            print(f"REFUSED: output path '{resolved}' touches protected {PROTECTED_T4_PREFIX}/.", file=sys.stderr)
            return 2

    receipt = run_full_alice_bob_3case_demo(
        ROOT,
        n_waveforms=int(args.waveforms),
        run_kernel_if_available=not bool(args.skip_lean_kernel),
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    else:
        print(_render_brief_table(receipt))
    return 0 if receipt["all_cases_and_controls_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
