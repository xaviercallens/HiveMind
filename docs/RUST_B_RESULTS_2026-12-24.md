# Rust part B (JEPA-X² DPO judge on Rust near-miss data): results (2026-12-24)

Pre-registration: `docs/E_LEAN_RUST_EXTENSION_PREREGISTRATION.md` (#1264; judge gate = the DPO v4 rule; E1 reported only, owner
decision of 23 Dec). The rule is applied unchanged. Receipts: `artifacts/experiments/E_LEAN_RUST_RUST_B_*_2026-12-24.json`,
`E_LEAN_RUST_RUST_SEED_GENERATION_2026-12-24.json`, `E_LEAN_RUST_RUST_RETRY_CHAIN_STATE_2026-12-24.json`.

## How it ran
The night chain's seed generation failed (first Ollama call timed out at 120 s, fixed in #1267). This is the **one relaunch** of the
Rust steps, from a frozen checkout of main with the fix, 24 Dec 08:50 → 11:58 UTC on the T4:
1. **Seed generation** (qwen2.5-coder:7b-instruct, mbpp-rs, 8 samples per task): 2,832 calls, COMPLETE.
2. **Labelling** by rustc + the task tests (CPU), then assembly: PASS. Train 150 clusters / 1,014 items, inner-val 17 / 126,
   held-out 65 / 610; length-only AUROC 0.500 in every split.
3. **DPO** (recipe c1, 400 steps, 3 seeds), held-out scored once.

## Verdict: NOT_MET

| Seed | Adapter AUROC | Base | Length-only | Δ vs base [95 % CI] | Δ vs length-only [95 % CI] |
|---|---|---|---|---|---|
| 1 | 0.738 | 0.743 | 0.502 | **−0.004 [−0.055, +0.052]** | +0.237 [0.194, 0.289] |
| 2 | 0.853 | 0.743 | 0.502 | +0.110 [+0.077, +0.143] | +0.352 [0.312, 0.392] |
| 3 | 0.745 | 0.743 | 0.502 | +0.002 [−0.038, +0.047] | +0.244 [0.209, 0.285] |

Held-out: 65 clusters, 299 valid and 299 near-miss programs (12 near-duplicates of train dropped). The rule needs the seed-1 CI lower
bound above 0 against the base model and a gain of at least +0.01: seed 1 gives −0.004 with a CI that spans 0, so the verdict is
NOT_MET. Seed 3 is flat; only seed 2 shows a clear gain.

## Reported only (no effect on the verdict)
- **E1** (false accepts among the judge's top 10 % of held-out items, owner's 20 % bar): adapter 5/60 = 8.3 % (cluster bootstrap
  [1.6 %, 21.6 %]) on seed 1, 6/60 on seed 2, 1/60 on seed 3; base model 11/60 = 18.3 %.
- **Inner-val** (17 clusters, 126 items): base 0.721 → adapter 0.829 / 0.871 / 0.801. The held-out set does not follow for seeds 1
  and 3.
- Training preference accuracy over the last 50 steps: 1.00 / 0.94 / 1.00.

## Reading
- On Rust the base model already ranks well (0.743, against 0.568 on Lean and about 0.57–0.60 in quantum and bio), so there is
  less room for the adapter, and the adapter does not add a reproducible gain: one seed of three improves, two do not.
- The gap between inner-val and held-out on seeds 1 and 3, with the training pairs fully fitted, points to over-fitting a small
  training set (150 clusters) and to high variance between seeds. This is a hypothesis, not a measured cause.
- E1 is lower than the base model on all three seeds, but it is a reported-only figure on 60 items with a wide interval; it does
  not offset the AUROC result.
- For the junior companion: on Rust, use the GWAYA verifier (Rust A MET) and the base model's ranking; do not deploy this adapter.

## Possible next steps (each needs its own pre-registration, modest thresholds)
- More training clusters (more tasks or sources than mbpp-rs alone; humaneval-rs stays reserved for Rust A).
- Early stopping on inner-val or fewer steps; a pre-declared multi-seed aggregation (mean of seeds or an ensemble) instead of a
  seed-1 gate, decided before any new run.

Limits: one recipe, one relaunch, near-misses produced by one generator model, ranking not proving.
