# GWAYA² × JEPA-X⁴ — Interlocked Architecture Specification (v2.0.0-alpha.1 / v4.0.0-alpha.1)

Status: **STAGE-0 SAFE INTERLOCK ACTIVE ON CPU; STAGE-1 FULL CONVERGENCE FAIL-CLOSED PENDING GPU RECEIPTS (`E17`, `E7b`, `GW-H1/H2`)**.

This document defines how **GWAYA²** and **JEPA-X⁴** interlock into one verification-first system without collapsing unverified research hypotheses into production claims.

## 1. Interlocked Dataflow

```mermaid
flowchart TD
    Q["Incoming Task / Prompt"] --> R["JEPA-X4 Router (JX-H4, 11 specialists + OOD)"]
    R --> G["Convergence Gate (Fail-Closed: E17 & E7b & GW-H1/H2 = MET)"]
    G -->|Stage-0 Safe Interlock| P0["GWAYA2 E16 Budget Plan (k-samples, 0 repair on 1.5B/7B)"]
    G -->|Stage-1 Full Convergence| P1["JEPA-X4 Looped Backbone + Good-View Critic + Terminal KV"]
    P0 --> GEN["Generator (Qwen2.5-Coder / Specialist, VRAM >= 4300 MiB free)"]
    P1 --> GEN
    GEN --> W["GWAYA2 Read-Only AST Wrapper + Untouched ast_audit.py"]
    W -->|Fail| ESC["Calibrated Escalation (1.5B -> 3B -> 7B)"]
    W -->|Pass| OR["Deterministic Oracles (bwrap / Math PoT / Lean 4.33 / ASan / Stim)"]
    OR -->|Pass| OUT["VERIFIED Output"]
    OR -->|Fail| ESC
```

Core architectural contract:
1. **Strict separation of roles**: **JEPA-X⁴** is the representation core, compact calibrated router (`JX-H4`), and latent critic. It **never** generates code on its own. **GWAYA²** owns generation budgeting, fail-closed verification, and escalation.
2. **Untouched vendored AST + read-only HiveMind wrapper**: `third_party/gwaya/ast_audit.py` remains byte-identical to upstream `v3.13.1`; `GWAYA²` stacks a read-only comment-marker check (`TODO`/`FIXME`/`XXX`/`HACK`) on top (`6/6 = 100%` hostile suite block vs `5/6` raw AST).
3. **E16-grounded inference budget (`GW-H1` + `GW-H2`)**: Real E16 T4 receipts (`771` problem runs) showed round `1–3` repairs rescued only **`1 / 115` (`0.87%`)** while burning `342` calls, whereas diverse sampling (`sample1 + sample2`) rescued `58`. `GWAYA²` defaults to `k_15b=4 / repair=0`, `k_3b=3 / repair=1`, `k_7b=2 / repair=0`, and escalates on AST/visible failure.
4. **Domain-aware `OrthoInj` guard (Part I `arXiv:2610.23036`)**: Prelude input injection improved coding (`HumanEval+ +5.49`, `MBPP+ +4.23`) but hurt math (`MATH500 -3.60`, `GSM8K -2.51`). `GWAYA² × JEPA-X⁴` automatically forces `enable_prelude_ortho_inj = False` on `lean4`, `physics`, and `math`.
5. **Geometric compatibility with `ker(V_0)` (Lean 4 Season 36 Theorem 172)**: `OrthoInj` preserves `ker(V_0)` (`P_0 = I - V_0^T V_0`) if and only if the prelude input lies in `ker(v_0)` (exact leakage formula machine-checked in Lean 4 and verified numerically on CPU by `verify_ortho_inj_ker_v0_leakage`).

## 2. Honest Epistemic Ledger (No Unverified Claims Promoted)

| ID | Subsystem | Description | Current Status | Anchor / PR |
|---|---|---|---|---|
| `ORTHO_INJ_KER_V0` | Interlock | Exact `OrthoInj` × `ker(V_0)` compatibility + Part II Lemma 1 + Amdahl bound | **`VERIFIED_LEAN4`** | PR `#1213` (`HiveMindSpec.lean` Thms 169–175, 0 `sorry`) |
| `JX_H4` | JEPA-X⁴ | Compact 11-specialist router (`< 2 ms/query`, `0%` OOD FP, `93.75%` hidden) | **`VERIFIED_CPU`** | PR `#1215` (`E_AUTORESEARCH_JXH4_CPU_SCREEN_2026-12-20.json`) |
| `GW_H4_WRAPPER` | GWAYA² | Read-only comment wrapper over untouched vendored `ast_audit.py` (`6/6` blocked) | **`VERIFIED_CPU`** | PR `#1215` & `gwaya2_jepax4_interlock.py` |
| `E17_JX_H1` | JEPA-X⁴ | Oracle-verified good views + spectral-gap weighted graph (`Quantum` first) | **`PREREGISTERED_PENDING_GPU`** | PR `#1207` (`E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md`) |
| `E7B_JX_H3` | JEPA-X⁴ | Huginn looped backbone + learned depth prior + real terminal KV sharing | **`PREREGISTERED_PENDING_GPU`** | PR `#1213` (`E7B_LOOPED_BACKBONE_TERMINAL_KV_PREREGISTRATION.md`) |
| `GW_H1_H2` | GWAYA² | Live T4 diverse `k`-sampling + calibrated escalation (`612.6 s` CPU projection) | **`PREREGISTERED_PENDING_GPU`** | PR `#1215` (`run_gw_h1_h2_judge.py --mode t4-live --owner-t4-go`) |
| `JX_H2_ORTHO_Q` | JEPA-X⁴ | Cross-specialist orthogonal rotation `Q ∈ O(k)` | **`DEFERRED_UNVERIFIED`** | Blocked on `E17 = MET` + `N >= 48` Quantum/Security |
| `GW_H3_RL_ROLLOUT` | GWAYA² | Rollout-state RL gradients (`2×` scoring+backward only, not end-to-end) | **`DEFERRED_UNVERIFIED`** | Blocked on `E7b = MET` + looped coder backbone (`Thm 175`) |
| `DISTILLED_PREFILL_179X` | GWAYA² | Distilled prefill student (`-1.0` to `-4.5` pts accuracy drop) | **`DEFERRED_UNVERIFIED`** | Unsuitable for fail-closed serving |
| `POLARQUANT_TERMINAL_KV` | Interlock | Terminal KV over PolarQuant 3-bit (downstream Rust quantized runtime) & TPU 14B (`xavuntu #1`) | **`DEFERRED_UNVERIFIED`** | Downstream of `E7b = MET` |

## 3. Fail-Closed Progression & Hardware Governance
- `evaluate_jepax4_convergence_gate()` refuses to switch from `STAGE0_SAFE_INTERLOCK` to `STAGE1_FULL_CONVERGENCE` unless:
  1. `E17 == "MET"`, `E7b == "MET"`, `GW_H1_H2_T4 == "MET"`, and `JX_H4_CPU == "MET"`;
  2. `hostile_ast_block_rate == 1.0`;
  3. `vram_free_mib >= 4,300` (`AGENTS.md` Tesla T4 headroom guard; `/opt/hivemind/t4/` untouched);
  4. `len(JEPA_X_SPECIALIST_REGISTRY) == 11`.
- GCP governance: Spot T4 only (`<= 150 USD/month` budget), VM stopped/deleted immediately after each run, ad-hoc teacher-student distillation remains frozen (2026-12-04), and Zenodo/HF publishing remains stage-only until tokens are supplied.
- Promotion order across PRs: `#1207` (`E17`) → `#1213` (`E7b` + Lean 4 Season 36) + `#1214` (`ROADMAP.md`, owner-only) + `#1215` (`AutoResearch-Verify` CPU + T4 handoff) + this PR (`GWAYA² × JEPA-X⁴` interlock).
