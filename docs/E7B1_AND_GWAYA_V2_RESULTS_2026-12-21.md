# E7b-1 and GWAYA confirmation v2: results (2026-12-21)

Both runs followed their pre-registrations (`docs/E7B_LOOPED_BACKBONE_TERMINAL_KV_PREREGISTRATION.md` with Amendments 1-2,
`docs/E_GWH12_VERIFIER_CONFIRMATION_V2_PREREGISTRATION.md`). No threshold, set or endpoint was changed after the runs started.
Receipts: `artifacts/experiments/E_E7B1_*_2026-12-21.json`, `E_AUTORESEARCH_GWH12_VERIFIER_CONFIRMATION_V2_T4_2026-12-21.json`.

## E7b-1 (looped backbone, terminal KV, OrthoInj): verdict NOT_MET

3 arms x 3 seeds, 120M-parameter models, 33.3M tokens per run (the pre-registered 100M was infeasible in the 3.5 h cap; Amendment 2), T4, 384 test sequences, 10,000 bootstrap resamples.
Run history: first launch out of memory at step 1 (micro-batch 8); relaunched with micro-batch 4 x accumulation 8 (same 32,768 tokens per step); hard-stopped at 16:30 with 8 of 9 runs done;
C seed 3 redone from scratch (its step-100 checkpoint could not be resumed on CUDA: RNG-state bug, not yet fixed in code).

| Gate | Result |
|---|---|
| G0 cache equivalence | MET |
| G1 terminal KV costs A no more than B | **not met**: delta-PPL under terminal KV is ~0 for **both** arms (A +2.3e-5, B -1.3e-5; A-B +3.6e-5, CI [0, 1e-4]). Fixed depth (B) did **not** break KV sharing here |
| G2 A at least as good as the memory-matched untied baseline C | **not met**: A is worse in all three seeds; log-PPL(A) - log-PPL(C) = +0.071 [0.067, 0.075] (PPL 32.35 vs 30.12) |
| G3 measured memory | MET: KV bytes at 2,048 context 100.7 MB -> 33.6 MB, **3.0x** (A and B) |
| G4 seed consistency | not met (per-seed A-B differences change sign) |
| Latency (reported) | A with terminal KV 20.1 ms/token vs C 7.9 ms (2.5x slower); batch 4: 196 vs 524 tokens/s |

Residual curves (share of tokens within tolerance 0.05): at loop 5 A 0.85-0.94, B 0.79-0.84; at loop 8 both 0.97-0.996.

Reading: the 3x KV saving is real and free at this scale, but it comes with **both** looped arms; the learned depth prior and OrthoInj show no measurable advantage over fixed depth, and the looped model is worse and slower than an untied model of the same physical memory.
Limits: 120M parameters, one third of the pre-registered tokens, one corpus, downstream probes not measured. This is evidence against the plan for this configuration, not a refutation of the idea at scale.
Consequence for the interlock: E7b is not MET, so Stage-1 convergence stays blocked and GW-H3 stays deferred.

## GWAYA verifier confirmation v2 (241 fresh MBPP problems): verdict INCONCLUSIVE

Primary endpoint `a` (differential testing); guards unchanged. Candidate vs control (E16 loop with the same VERIFIED meaning):

| Tier | VERIFIED | false-VERIFIED (Wilson 95 %) | limit | pass@1 cand / ctl | decision |
|---|---|---|---|---|---|
| 1.5b | 99 | 5.1 % = 5/99 [2.2, 11.3] | 7.5 % | 0.680 / 0.647 | INCONCLUSIVE: 99 VERIFIED < 100 floor |
| 3b | 134 | 5.2 % = 7/134 [2.6, 10.4] | 7.5 % | 0.763 / 0.768 | PASS |
| 7b | 166 | 4.2 % = 7/166 [2.1, 8.4] | 5.5 % | 0.884 / 0.884 | PASS (candidate = control loop: trivial for non-regression) |

The 1.5b tier missed the pre-registered floor by one VERIFIED candidate; the floor is not lowered. `primary_pass` is false.
Visible-test-only VERIFIED (Stage-A meaning) on the same set: 18.3 % (1.5b), 14.1 % (3b), 8.9 % (7b) false-VERIFIED, all above their limits: differential testing roughly **cuts false-VERIFIED by a factor of 2 to 3**.
Reported only: the whole ladder 1.5b -> 3b -> 7b with A: 185 of 241 VERIFIED (coverage 76.8 %), false-VERIFIED 5.4 % = 10/185 [3.0, 9.7], 3,309 GPU seconds; starting at 3b: 181 VERIFIED, 5.0 % [2.6, 9.2], 2,841 s.
Limits: one seed, MBPP only, Wilson intervals are wide (the 7.5 % limit lies inside the 1.5b and 3b intervals), choices per tier were made after seeing v1.
