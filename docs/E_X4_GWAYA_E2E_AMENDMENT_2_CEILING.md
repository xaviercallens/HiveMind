# E-X4-GWAYA-E2E, amendment 2: ceiling of wrong answers at 20 % (28 December 2026)

**Written after the test result was seen.** On 28 December 2026 the owner set the ceiling of wrong answers among the accepted ones to **20 %**, after reading the test result
(S2: 11.5 %, against the registered ceiling of 7.5 %). This is a post-hoc change: it is recorded as such, the registered verdict stays written next to the amended one, and no new
run was made. The test split stays consumed.

| Rule for S2 | Registered | Amended |
|---|---|---|
| accepted answers | at least 100 | unchanged |
| wrong answers among the accepted | at most 7.5 % | **at most 20 %** |
| wrong rate below R's | yes | unchanged |
| share of R's correct answers kept, lower bound | at least 0.80 | unchanged |

## The existing test receipt read with this ceiling

Re-evaluation: `artifacts/experiments/E_X4_GWAYA_E2E_TEST_S2_REEVALUATION_AMENDMENT_2.json`, computed from the unchanged receipt `E_X4_GWAYA_E2E_TEST_S2_2026-12-28.json`.

| Arm | Wrong answers | Registered verdict | Verdict with the 20 % ceiling |
|---|---|---|---|
| S2 | 11.5 % (95 % interval 7.0 to 18.3) | FAIL | **PASS**; it also replaces S (11.1 more points of correct answers, interval 6.8 to 16.1) |
| S | 11.8 % | FAIL | FAIL (it keeps only 0.76 of R's correct answers, lower bound 0.68) |

Read with care: the ceiling was chosen knowing the number, so the amended PASS is not the confirmation a pre-registered test gives. The upper end of S2's interval (18.3 %) is below 20 %.
R, the plain ladder, is at 20.8 % and would not meet the ceiling either. Nothing is promoted or released by this amendment; a release of S2 is a separate decision.
