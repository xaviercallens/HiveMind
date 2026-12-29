# E-X4-GWAYA-E2E arm S3: results (29 December 2026)

**Verdict: S3 FAIL.** S3 is the 7b cross-check of the smaller models' answers (amendment 3). It passes neither the owner's 7 % ceiling (amendment 5, written before the result) nor the 20 % one.
It is not validated (see the update at the end: released as experimental).

- Dev receipt: `artifacts/experiments/E_X4_GWAYA_E2E_DEV_S3_2026-12-28.json` (sha256 `a91b083e784415a7…`), MBPP, 81 problems.
- Test receipt: `artifacts/experiments/E_X4_GWAYA_E2E_HUMANEVAL_TEST_S3_RUN2.json` (sha256 `086f3efac553e617…`), 160 HumanEval problems, run once on 29 Dec 06:46 → 08:08 UTC, code `464adbd9`, tree clean.
  This is the second run allowed by the owner after the harness abort of amendment 4.

| | R | S | S2 | **S3** |
|---|---|---|---|---|
| Dev (MBPP, 81): accepted / wrong | 74 / 7 (9.5 %) | 54 / 4 (7.4 %) | 70 / 6 (8.6 %) | 66 / 3 (**4.5 %**) |
| Test (HumanEval, 160): accepted | 156 | 112 | 129 | 124 |
| Test: correct | 124 | 94 | 110 | 108 |
| Test: wrong (95 % interval) | 32, 20.5 % (14.9–27.5) | 18, 16.1 % | 19, 14.7 % (9.6–21.9) | **16, 12.9 % (8.1–19.9)** |

| S3 rule (test) | Needed | Obtained | |
|---|---|---|---|
| accepted | ≥ 100 | 124 | pass |
| wrong among accepted, amendment 5 | ≤ 7 % (target 5 %) | 12.9 % | **fail** |
| wrong among accepted, amendment 3 | ≤ 20 % | 12.9 % | pass |
| wrong rate below R | yes | −7.6 points (−12.7 to −2.8) | pass |
| share of R's correct kept, lower bound | ≥ 0.80 | 0.871 (**0.789**–0.957) | **fail** |

S3 against S2: 1.8 points fewer wrong answers (−4.6 to +0.3), 1.3 points fewer correct (−3.8 to +1.3). Neither difference is clear, so S3 does not improve on S2.

## Reading
- The dev gain did not carry over. On HumanEval, 15 of the 99 accepted 1.5b answers are still wrong after the 7b cross-check: the 7b sample often agrees with a wrong answer, so the cross-check catches only 2 more of them than S2.
- As in v3, the 7b's own answers stay clean (0 of 11 wrong). The errors come from the 1.5b answers that the judge accepts.
- HumanEval had been used before (v3), so this is a confirmation on a benchmark used before. Dev had only 81 problems, and its 4.5 % (3 wrong answers) was a small number.
- A further step should not reuse these sets. For example: the 7b alone as the generator for code, which v3 measured at 5.3 % wrong. That needs fresh problems and a new pre-registration.

**Update, 29 December 2026:** the owner released S3 as an **experimental** configuration (HiveMind v3.12.0), not as validated. The reasons and the plan saved for later (aim for about 12 %, then larger models, on fresh problems) are in `docs/X4_GWAYA_RELEASE_SPEC.md` §5.1 and §8.
