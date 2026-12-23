# GWAYA verifier confirmation v3 (HumanEval): results (2026-12-23)

Pre-registration: `docs/E_GWH12_VERIFIER_CONFIRMATION_V3_PREREGISTRATION.md` (merged #1256; modest single guard: false-VERIFIED ≤ 7.5 %,
floor 70 VERIFIED). Receipt: `artifacts/experiments/E_GWH12_VERIFIER_CONFIRMATION_V3_T4_HUMANEVAL_2026-12-23.json`
(sha256 `4d67b5c0…0144`, complete, 160 of 160 problems, no resume). T4, 23 Dec 06:25 → 07:14 UTC; runner commit e4744c9b.

## Verdict: NOT_MET (one configuration fails, as the pre-registered table says)

| Configuration | VERIFIED / 160 | false-VERIFIED | Rate (Wilson 95 %) | Guard 7.5 % | Decision |
|---|---|---|---|---|---|
| 3b alone | 104 | 13 | 12.5 % [7.5, 20.2] | 1000·13 > 75·104 | **FAIL** |
| **7b alone** | 114 | 6 | **5.3 %** [2.4, 11.0] | 1000·6 ≤ 75·114 | **PASS** |
| Ladder 3b → 7b | 126 | 14 | 11.1 % [6.7, 17.8] | 1000·14 > 75·126 | **FAIL** |

Reported only (never gating): accepted-correct rate, ladder minus 7b alone, +0.025 [−0.019, 0.069] (paired bootstrap, 10,000);
visible pass@1 0.9625 for both tiers (HumanEval's first assert is easy); GPU time 598 s (3b) and 1,847 s (7b).

## Reading
- **7b alone confirms the v2 picture**: 5.3 % false-VERIFIED on a new benchmark (v2 on MBPP: 4.2 %). With the owner's modest reading
  (4–5 % is already good) this is the usable configuration.
- **3b is not reliable on HumanEval**: 12.5 % false-VERIFIED (v2 on MBPP: 5.2 %). The ladder inherits the 3b errors (11.1 %), so the
  ladder 3b → 7b proposed after v2 is **not** supported; its coverage gain (+12 VERIFIED, +0.025 ACC, CI includes 0) does not pay for it.
- Limits: one seed; HumanEval may be in the models' pre-training; Wilson intervals are wide (the 7b interval reaches 11 %); the visible
  test is a single easy assert, which makes VERIFIED depend almost entirely on differential testing.
- Consequence for the open-weight stack: GWAYA with 7b alone (or larger) as the default verifier; drop 3b from the ladder.
