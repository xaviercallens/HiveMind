# JEPA-X² DPO v3 sweep: results (2026-12-22)

Pre-registration: `docs/E_JEPAX2_DPO_V3_PREREGISTRATION.md` (rule applied as written, nothing changed after seeing results).
Receipts: `artifacts/experiments/E_JEPAX2_DPO_V3_{QUANTUM,BIO}_{PLAN,SELECTION,HELDOUT_SEED1..3,FINAL}_*.json` (copied byte-for-byte from the run directory).
Run: T4, 21 Dec 19:40 → 22 Dec 02:50 UTC, 8 configurations per domain, selection on the inner validation split only,
then one held-out scoring of the selected configuration (seed 1) plus two replication seeds.

**Verdict: Quantum NOT_MET, Bio NOT_MET.** In both domains seed 1 fails the "CI lower bound of Δ vs length-only > 0" condition,
so by §Replication the domain is NOT_MET whatever the replication seeds show.

Leakage check (from `plan.json`): cluster-disjoint split, seed 20261221; overlaps raw/held-out, train/held-out, train/val,
val/held-out are all **0** in both domains.

## Seed 1, held-out (cluster bootstrap, 10,000 draws, 95 % CI)

| Domain (config, step) | Adapter AUROC | Base | Δ vs base | Length-only | Δ vs length-only | Length-matched Δ |
|---|---|---|---|---|---|---|
| Quantum (c8, 400) | 0.562 | 0.517 | +0.045 [0.008, 0.083] | **0.629** | −0.067 [−0.135, −0.016] | +0.065 [0.028, 0.102] (0.650 vs 0.585, n = 142) |
| Bio (c1, 400) | 0.584 | 0.499 | +0.085 [0.013, 0.160] | 0.501 | +0.083 [−0.027, 0.182] | +0.099 [0.051, 0.155] (0.677 vs 0.579, n = 194) |

Held-out sizes: Quantum 270 items (181 positive), 32 clusters; Bio 330 items (200 positive), 32 clusters.

## Replication (point estimates; reported, not used for the verdict once seed 1 fails)

| Domain | Seed | Δ vs base | Δ vs length-only | Length-matched Δ | Same sign |
|---|---|---|---|---|---|
| Quantum | 2 | +0.146 | +0.034 | +0.109 | yes |
| Quantum | 3 | +0.033 | −0.079 | +0.033 | **no** |
| Bio | 2 | +0.059 | +0.056 | +0.054 | yes |
| Bio | 3 | +0.055 | +0.052 | +0.048 | yes |

## Reading

- **Negative:** in Quantum the adapter still does not beat "prefer the longer answer" (0.629); the gap is significant. This repeats
  the v2 finding (21 Dec) with a sweep over 8 configurations instead of one.
- **Positive signal (not a pass):** at equal length the adapter beats the base model in both domains, with CIs excluding 0.
  In Bio all three seeds point the same way on all three contrasts, but the seed-1 CI against length-only touches 0.
- Not promotable; no adapter is registered. A further attempt needs data in which length no longer predicts validity
  (Quantum), or more held-out clusters (Bio power), pre-registered before it runs.
