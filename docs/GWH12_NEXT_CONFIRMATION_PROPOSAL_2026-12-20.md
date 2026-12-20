# GW-H1/H2: proposal for the next confirmation (draft, not a pre-registration)

Written 2026-12-20 after the verifier confirmation (`docs/GWH12_VERIFIER_CONFIRMATION_RESULT_2026-12-20.md`, NOT MET). Becomes binding only
once the owner accepts it and it is committed as a pre-registration before any run.

## What the two T4 runs established
- VERIFIED = "passes one visible assert" gives 7-12 % false-VERIFIED for every policy, control included.
- Differential testing (A) cuts that to 4.3-4.5 % on 3b and 7b, to 8.3 % on 1.5b, and loses 12-20 % of the true VERIFIED.
- Property tests (B) change nothing measurable: dropped.
- The candidate escalation policy (fewer samples, no repair) is neutral on 1.5b and 3b but costs 3.0 points of visible pass@1 on 7b.

## Proposed design v2
1. **VERIFIED := A** (two independently sampled accepted candidates agree on generated inputs), every tier.
2. **Per-tier policy:** candidate policy on 1.5b and 3b; the E16 loop (3 initial candidates, 3 repair rounds) kept on 7b.
3. **1.5b:** VERIFIED needs agreement of **three** accepted candidates (two extra samples) instead of two. Secondary, reported only:
   the ladder started at 3b.
4. **Primary endpoint:** all three tiers pass the unchanged guards (false-VERIFIED <= 7.5 / 7.5 / 5.5 %, visible pass@1 >= control - 1 point,
   at least 100 VERIFIED per tier, else INCONCLUSIVE). Also reported: the ladder as a whole (what a user gets).
5. **Fresh set:** the 243 MBPP `full/test` problems that are not in `sanitized/test`. Never used by E16, Stage A or the confirmation.
   Smaller than 398: the 100-VERIFIED floor may make 1.5b INCONCLUSIVE.
6. One seed; estimated 1.5 h of T4 (from today's 2 h 25 for 398 problems, not measured).

## Open for the owner
- Accept, change or reject points 2 and 3 (they were chosen after seeing today's per-tier results).
- After this set, MBPP has no unused problems left: a further confirmation needs another benchmark (HumanEval has no visible test in our format).
