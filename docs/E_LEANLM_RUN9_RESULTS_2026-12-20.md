# Run 9 result: LeanLM, 5 seeds, balanced LeanMaster corpus as extra training data (2026-12-20)

Pre-registration: `docs/E_LEANLM_RUN9_5SEED_PREREGISTRATION.md`. Run: 400 steps per seed, control negatives, Run 8 40-trap test set.
Receipts: `artifacts/experiments/run9_leanlm_5seed/` (SHA-256 of each file in `SHA256SUMS`).

| seed | base AUROC | trained AUROC | paired gain | trained acc |
|---|---|---|---|---|
| 20261219 | 0.5483 | 0.6418 | +0.0935 | 0.5807 |
| 20261220 | 0.5483 | 0.6384 | +0.0901 | 0.6016 |
| 20261221 | 0.5483 | 0.6376 | +0.0893 | 0.6042 |
| 20261222 | 0.5483 | 0.6365 | +0.0882 | 0.5807 |
| 20261223 | 0.5483 | 0.6360 | +0.0877 | 0.5964 |

- Mean trained AUROC 0.6381; mean base 0.5483 (identical base across seeds).
- Mean paired gain +0.0898; seed SD 0.0023; seed-level 95 % t-interval [+0.0869, +0.0926].

## Status (honest)
- **Not validated.** The interval above is over seeds only. The protocol requires a task-level bootstrap, which needs per-trap scores that the receipts do not save.
- The 40-trap test set has an AUROC sampling error of the order of 0.07, which is larger than the seed interval. The gain is within that error.
- The bar is paired gain >= +0.02 on this set with the lower 95 % bound above 0 (revision in `docs/MODEL_TARGETS_PROTOCOL.md`). The point estimate is above it; the validation is not done.
- Comparability: the 0.715 of Run 5 is on the trap v3 set, not this one.
- Next step to validate: save per-trap scores and enlarge the trap set (several hundred traps).
