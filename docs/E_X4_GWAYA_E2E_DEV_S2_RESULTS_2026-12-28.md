# E-X4-GWAYA-E2E: arm S2 on the development split (28 December 2026)

Protocol: `docs/E_X4_GWAYA_E2E_PREREGISTRATION.md` and amendment 1, `docs/E_X4_GWAYA_E2E_AMENDMENT_S2.md`. Receipt: `artifacts/experiments/E_X4_GWAYA_E2E_DEV_S2_2026-12-28.json`
(file SHA-256 `b8dfa6b22c03a26806ae681cecb59163c844fac4be18aec37fb0185842d4c1d1`).

**This is the development split (81 problems), not the test split.** The 162 test problems were not touched. The harness verdict for S2 is `INCONCLUSIVE`
(it asks for at least 100 accepted answers, which 81 problems cannot give). The run was made on the Tesla T4 under the shared lease, on the code of the registered
amendment (`3ba9bef2`, tree not modified).

## What S2 is

S2 is S, but when the GWAYA judge refuses an answer, the problem goes to the next larger model instead of ending. R is three models tried in order; S adds the judge; "correct" means that the hidden tests pass.

## Numbers (81 problems)

| | R | S | S2 |
|---|---|---|---|
| Accepted | 74 | 55 | 71 |
| Accepted and correct | 66 | 51 | 65 |
| Accepted and wrong | 8 of 74 (10.8 %) | 4 of 55 (7.3 %) | 6 of 71 (8.5 %, 95 % interval 3.9 to 17.2) |
| Abstentions | 7 | 26 | 10 |
| Model time on the GPU | 617 s | 757 s | 930 s |

S2 against R: **0.985** of R's correct answers kept (interval 0.921 to 1.05); wrong answers 6 against 8 (difference −2.4 points, interval −6.6 to +0.6). S2 against S: +17.3 points in the share of the 81 problems answered correctly (9.9 to 25.9), and +1.2 points in the wrong-answer rate (−2.3 to +5.7).

Problem by problem, S2 against R:

| | Problems |
|---|---|
| Correct in both | 63 |
| Wrong in R, correct in S2 (the larger model answered after a refusal) | 2 (mbpp-186, mbpp-510) |
| Correct in R, abstained in S2 | 3 (mbpp-150, mbpp-243, mbpp-347) |
| Wrong in both | 6 |
| Abstained in both | 7 |
| **New wrong answer in S2** | **0** |

## The rule written in advance

The amendment says a test run is proposed to the owner only if S2 keeps at least 0.87 of R's correct answers **and** its wrong rate is below R's. Both hold (0.985; 8.5 % against 10.8 %). That proposes a test run. It does not start one: the test split is scored once, on the owner's explicit word.

## Read this too

- The interval of the wrong-answer difference includes 0 (−6.6 to +0.6), and with 6 and 8 wrong answers out of 71 and 74 the data cannot separate S2 from R on that point.
- All six wrong answers of S2 are also wrong in R: neither the visible test nor the judge sees them. S2 removed two of R's wrong answers and added none, but it does not fix the cases where the models agree on a wrong answer.
- The rule of the amendment for "S2 passes" also asks for at most 7.5 % wrong answers. S2 has 8.5 % on dev, so it would **not** pass that rule on these numbers. The rule for proposing a test run is the weaker one above.
- S was run again inside this run and gave 55 accepted and 51 correct, where the first run of 27 December gave 56 and 52 (R is identical). The judge draws a second answer, so the measure is not reproducible to the unit; the difference of one problem is within that noise.
- The development problems have been seen twice now (27 and 28 December). This run chooses, it does not confirm.
- S2 costs 51 % more model time than R on the GPU (930 s against 617 s).

Nothing is promoted and nothing is released.
