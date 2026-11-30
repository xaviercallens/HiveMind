#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Launch or Benchmark the Live `JEPA-LeanLM` Endpoint (`http://127.0.0.1:8094`) on User's Local Research Use Cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.jepa_leanlm_server import (  # noqa: E402
    JepaLeanLMEngine,
    create_jepa_leanlm_fastapi_app,
)


def run_five_user_research_use_cases(
    engine: JepaLeanLMEngine,
    *,
    use_ollama: bool = False,
) -> dict[str, object]:
    """Execute 5 end-to-end use cases across String Theory, K3 Dark Matter, Navier-Stokes, Optimal Universality, and Veridials."""
    use_cases = [
        (
            "UC1_String_Theory_K3xT2_Moonshine_and_Tadpole",
            "user_string_vacua_dualscale",
            "theorem tadpole_conservation (flux n : ℕ) (h : flux + n = 24) : n ≤ 24 ∧ (flux = 0 → n = 24)",
            "theorem tadpole_flux_bound_24 (flux n : ℕ) (h : flux + n = 24) : flux ≤ 24 ∧ (n = 0 → flux = 24)",
        ),
        (
            "UC2_Astrophysics_K3_Fuzzy_DarkMatter_Swampland_LVS",
            "user_k3_darkmatter_swampland",
            "theorem positive_diagonal_of_sylvester (a b c : ℝ) (h : sylvester_criterion_2x2 a b c) : a > 0 ∧ c > 0",
            "theorem sylvester_trace_positive (a b c : ℝ) (h : sylvester_criterion_2x2 a b c) : a + c > 0",
        ),
        (
            "UC3_NavierStokes_MechanicaFluidorum_Dyadic_Shell_Flux",
            "user_navierstokes_mechanica",
            "theorem bounded_partial_sums_iff (f : ℕ → ℝ) (C : ℝ) (hf : ∀ n, 0 ≤ f n)",
            "theorem dyadic_shell_flux_telescope_two (f0 f1 f2 : ℝ) : (f0 - f1) + (f1 - f2) = f0 - f2",
        ),
        (
            "UC4_Optimal_Universality_CKMRV_Triangular_Lattice",
            "user_optimal_universality_triangular",
            "theorem triangular_universally_optimal {ρ : ℝ} (hρ : 0 < ρ) : UniversallyOptimal ρ ((Real.sqrt ρ)⁻¹ • A)",
            "theorem riesz_energy_lower_bound_refl (E_A E_C : ℝ) (h_opt : E_A ≤ E_C) (δ : ℝ) (hδ : 0 ≤ δ) : E_A ≤ E_C + δ",
        ),
        (
            "UC5_Veridials_Lean_Certified_Rust_SUNDIALS_CVODE_and_PortHamiltonian",
            "user_veridials_rust_sundials",
            "theorem cvRcheck1_status_sound (p : CVodeMemPtr) : cvRcheck1StatusOK (cvRcheck1_spec p)",
            "theorem veridials_suni_power_equiv (base exponent : Int) : (if exponent < 1 then 1 else base ^ (Int.toNat exponent)) = (if h : exponent < 1 then 1 else base ^ (Int.toNat exponent))",
        ),
    ]
    results: dict[str, object] = {}
    for uc_name, dom_filter, query, new_corollary_sig in use_cases:
        res_a = engine.prove_and_verify(query, domain_filter=dom_filter, top_k=3, use_ollama=False)
        res_b = engine.prove_and_verify(
            new_corollary_sig,
            domain_filter=dom_filter,
            top_k=2,
            use_ollama=use_ollama,
        )
        results[uc_name] = {
            "domain_filter": dom_filter,
            "option_a_jepa_fast_endpoint": {
                "query": query,
                "elapsed_ms": res_a["elapsed_ms"],
                "audit_passed": res_a["triaxial_epistemic_audit"]["passed"],
                "top_retrieved_file": res_a["retrieved_context"][0]["file_path"] if res_a["retrieved_context"] else None,
                "top_hybrid_score": res_a["retrieved_context"][0]["hybrid_score"] if res_a["retrieved_context"] else 0.0,
                "top_jepa_latent_cosine": res_a["retrieved_context"][0]["jepa_latent_cosine"] if res_a["retrieved_context"] else 0.0,
                "synthesized_lean4_module": res_a["full_lean4_module"].strip(),
                "receipt_sha256": res_a["receipt_sha256"],
            },
            "option_b_ollama_jepa_leanlm_new_corollary": {
                "new_corollary_signature": new_corollary_sig,
                "ollama_used": res_b["ollama_used"],
                "ollama_model": res_b["ollama_model"],
                "elapsed_ms": res_b["elapsed_ms"],
                "audit_passed": res_b["triaxial_epistemic_audit"]["passed"],
                "ollama_raw_response": res_b["ollama_raw_response"],
                "synthesized_lean4_module": res_b["full_lean4_module"].strip(),
                "receipt_sha256": res_b["receipt_sha256"],
            },
        }
    return {
        "total_indexed_theorems": len(engine.theorems),
        "counts_by_source": engine.counts_by_source(),
        "use_ollama": use_ollama,
        "use_cases": results,
        "all_5_use_cases_verified": all(
            bool(v["option_a_jepa_fast_endpoint"]["audit_passed"])
            and bool(v["option_b_ollama_jepa_leanlm_new_corollary"]["audit_passed"])
            for v in results.values()
            if isinstance(v, dict)
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8094)
    parser.add_argument("--test-use-cases-only", action="store_true")
    parser.add_argument("--use-ollama", action="store_true")
    parser.add_argument(
        "--report-out",
        type=Path,
        default=ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_USER_USE_CASES_2026-11-30.json",
    )
    args = parser.parse_args(argv)

    engine = JepaLeanLMEngine()
    if args.test_use_cases_only:
        report = run_five_user_research_use_cases(engine, use_ollama=args.use_ollama)
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["all_5_use_cases_verified"] else 1

    import uvicorn

    app = create_jepa_leanlm_fastapi_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
