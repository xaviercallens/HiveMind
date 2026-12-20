# GW-H1/H2 verifier confirmation on the T4: result (2026-12-20)

Pre-registration: `docs/E_GWH12_VERIFIER_CONFIRMATION_PREREGISTRATION.md` with Amendment 1 (primary endpoint `a`), commit d8dbb6ae (clean).
Run 10:38-13:03 UTC, 398 fresh mbpp-train problems, one seed. Receipt: `artifacts/experiments/E_AUTORESEARCH_GWH12_VERIFIER_CONFIRMATION_T4.json`.

**Verdict: primary_pass = false (NOT MET).** Candidate policy with differential testing (A) as the meaning of VERIFIED:

| tier | false-VERIFIED (limit) | candidate vs control visible pass@1 | decision |
|---|---|---|---|
| 1.5b | 8.3 % = 20/240 (7.5 %) | 0.779 vs 0.764 | FAIL (false-VERIFIED) |
| 3b | 4.3 % = 11/258 (7.5 %) | 0.819 vs 0.819 | PASS |
| 7b | 4.5 % = 13/292 (5.5 %) | 0.859 vs 0.889 | FAIL (pass regression -3.0 points, limit -1) |

What the run shows:
- A lowers false-VERIFIED markedly on every tier, for control and candidate alike (1.5b 11.3 → 8.3 %, 3b 11.7 → 4.3 %, 7b 7.0 → 4.5 %), at a cost in true VERIFIED (1.5b 275 → 220, 3b 288 → 247, 7b 318 → 279).
- B (property tests) changes almost nothing (1.5b 11.2 %, 3b 11.5 %, 7b 7.1 %), as the offline measurement suggested. `ab` ≈ `a`.
- The candidate escalation policy itself costs accuracy on 7b (fewer samples, no repair): -3.0 points of visible pass@1. That failure does not depend on the verifier.

Not claimed: one seed; MBPP only; a PASS on 3b alone promotes nothing (all three tiers were required). No threshold or endpoint was changed after the run started.
