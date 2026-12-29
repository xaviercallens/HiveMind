# E-X4-GWAYA-E2E, amendment 3: arm S3 (a 7b sample confirms the smaller models) (28 December 2026)

Written and merged **before** any S3 run. Owner's request, 28 December 2026: improve JEPA-X⁴ and test it again.

## Why
On the consumed MBPP test split (162 problems; `docs/E_X4_GWAYA_E2E_TEST_S2_RESULTS_2026-12-28.md`), the wrong answers that S2 accepted came from the small models:
11 of 85 accepted 1.5b answers were wrong, 3 of 23 from the 3b, and 0 of 14 from the 7b. The GWAYA v3 confirmation pointed the same way (7b alone 5.3 % wrong, 3b 12.5 %).
This diagnosis looked at the consumed test split. So S3 cannot be judged on it: see "Problem set" below.

## Arm S3
S3 is S2 with one change. An answer from a model smaller than the 7b is accepted only if it also passes judge A against a **7b** sample: up to 3 draws, the first that
passes the visible test, then the same differential check on generated inputs. A refused cross-check counts as a refusal of judge A, so the ladder goes on to the next
larger model, as in S2. A 7b answer needs no cross-check. Nothing else changes: same models, same seeds, same layer (`a9214596…`).

## Problem set
- **Selection (dev):** the MBPP dev split (81 problems), arms R, S, S2 and S3, once.
- **Test:** the 160 frozen HumanEval problems of the v3 confirmation (`artifacts/experiments/GWAYA_V3_HUMANEVAL_SPLIT.json`, ids sha256 `a3545e0c…`), arms R, S, S2 and S3, once.
  The run uses its own ledger, `E_X4_GWAYA_E2E_HUMANEVAL_TEST_CONSUMED.json`.
  **HumanEval is not new to the project.** v3 ran the 3b and the 7b on it with the same judge, and that result is one reason for the S3 design.
  No S3 output on HumanEval exists, and nothing in S3 was tuned on it. MBPP has no unused problems left. The result is therefore a confirmation on a benchmark used before, not on fresh data.

## Rules (frozen in `S3_RULES` and in the config hash)
S3 is judged against R by the four S rules, with the owner's ceiling of amendment 2:

| Rule | Needed |
|---|---|
| accepted answers | at least 100 |
| wrong answers among the accepted | **at most 20 %** (the Wilson lower bound above 20 % is a decisive fail) |
| wrong rate below R's | yes |
| share of R's correct answers kept, lower bound | at least 0.80 |

- **S3 improves on S2** if it passes, its wrong rate is below S2's, and the lower bound of the share kept stays at least 0.80.
- The reading with the registered 7.5 % ceiling is reported next to it (`verdict_at_7_5_percent`).
- The test verdict is published whatever it is, without a new draw or setting.
- If the dev run already shows S3 below 100 accepted answers, the test still runs once, as pre-registered here, and the result is reported as it comes.

Nothing is promoted or released by this amendment.
