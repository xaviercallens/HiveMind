# E-X4-GWAYA-E2E: arms R, S and S2 on the test split (28 December 2026)

**Verdict: S2 FAIL, S FAIL.** The test split (162 problems) was scored once, on the owner's explicit word, with the configuration of the development receipt (`config_sha256` `81397aec…`, code `3ba9bef2`, tree not modified).
Receipt: `artifacts/experiments/E_X4_GWAYA_E2E_TEST_S2_2026-12-28.json` (SHA-256 `4750ffb322960b54090df0f5a2cf8a3da44aa640455d49ad2a578c2dd75f6577`). Protocol: `docs/E_X4_GWAYA_E2E_PREREGISTRATION.md` and `docs/E_X4_GWAYA_E2E_AMENDMENT_S2.md`.

| | R | S | S2 |
|---|---|---|---|
| Accepted | 149 | 102 | 122 |
| Accepted and correct | 118 | 90 | 108 |
| Accepted and wrong | 31 (20.8 %, 95 % interval 15.1 to 28.0) | 12 (11.8 %, 6.9 to 19.5) | 14 (11.5 %, 7.0 to 18.3) |

| Rule for S2 (written before the run) | Needed | Obtained | |
|---|---|---|---|
| accepted answers | at least 100 | 122 | pass |
| wrong answers among the accepted | at most 7.5 % | 11.5 % | **fail** |
| wrong rate below R's | yes | 11.5 % against 20.8 %, difference −9.3 points (−15.3 to −3.7) | pass |
| share of R's correct answers kept, lower bound | at least 0.80 | 0.915 (0.841 to 0.991) | pass |

S2 does not replace S formally (it does not pass), although it gives 11.1 points more correct answers than S (6.8 to 16.1) with the same wrong rate (−0.3 points, −2.5 to +2.4).

Problem by problem, S2 against R: 102 correct in both, 6 wrong in R and correct in S2, 14 correct in R and abstained in S2, **2 correct in R and wrong in S2** (a larger model's wrong answer passed the judge after it refused R's right one), 12 wrong in both, 13 wrong in R and abstained in S2, 13 abstained in both.

## Reading

- The judge halves the wrong answers of the plain ladder (20.8 % to 11.5 %) and keeps 92 % of its correct ones. It does not reach the 7.5 % ceiling that was set.
- R makes twice as many wrong answers on the test split as on the development split (20.8 % against 10.8 %): the development problems were easier, so the dev run's 8.5 % for S2 was optimistic.
- The test split is now consumed for this configuration. Any change to the judge needs a new amendment and fresh problems.

Nothing is promoted and nothing is released.
