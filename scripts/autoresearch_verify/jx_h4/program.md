# AutoResearch-Verify: JX-H4 Compact Calibrated Routing Head (CPU-Only, 0 USD GCP)

Status: **READY & EXECUTABLE ON CPU** (`0 MiB` GPU VRAM, `0 USD` GCP cost).

## 3-File Contract
1. **Contract (frozen)**: `scripts/autoresearch_verify/jx_h4/program.md` (this file).
2. **Judge (frozen)**: `scripts/autoresearch_verify/jx_h4/run_jx_h4_cpu_screen.py` — disjoint splits (`train`, `dev_slice_1` n=48, `dev_slice_2` n=48, `hidden_vault` n=48 wrapped in `SingleShotHiddenVault`), 11-specialist registry invariant (`len(JEPA_X_SPECIALIST_REGISTRY) == 11`), paired bootstrap (`10,000` resamples, 95% CI), noise control `T2b`, confirmation `T7`, append-only `results.tsv`.
3. **Single mutable file**: `scripts/autoresearch_verify/jx_h4/routing_policy.py` (`CANDIDATE_CONFIG` only).

## Rules (Verification-First)
- **Mutable surface**: edit ONLY `routing_policy.py`. Never edit the judge, datasets, guards, or `JEPA_X_SPECIALIST_REGISTRY`.
- **Stage A (Screening on `dev_slice_1`)**:
  - Primary metric: per-item routing accuracy (exact adapter match across all 11 specialists + OOD `fallback_swarm`), with secondary reporting of Macro-F1, ECE, OOD false-route rate, and `ms/query`.
  - Noise control (`T2b`): measure the baseline accuracy gap between `dev_slice_1` and `dev_slice_2`; any candidate improvement must clear both the paired 95% CI (`ci95_low > 0`) and the registered noise floor.
  - Anti-overfitting cap: at most **12 trials** on `dev_slice_1`, then confirm the top candidate on `dev_slice_2` (`T7`).
  - Domain non-regression guard: no single domain may regress by more than `0.02` (`2.0` percentage points) relative to the baseline keyword router.
  - OOD safety guard: OOD false-route rate must not worsen relative to baseline.
- **Stage B (Single-shot hidden vault)**:
  - Run the confirmed champion **once** through `SingleShotHiddenVault` (`hidden_vault`, n=48, never read during Stage A).
  - Report MET or NOT_MET verbatim in `artifacts/experiments/E_AUTORESEARCH_JXH4_CPU_SCREEN_2026-12-20.json`.
- **Anti-stagnation**: after 5 consecutive `discard` rows in `results.tsv`, switch structural axis (e.g. char n-grams vs word-only, hybrid keyword prior on/off, OOD margin gating) instead of micro-tuning one scalar.
- **Git discipline**: log every trial (including all `discard` rows) to `results.tsv` (append-only, untracked/separate from `git revert`). Never use `git reset --hard` on a shared branch.
