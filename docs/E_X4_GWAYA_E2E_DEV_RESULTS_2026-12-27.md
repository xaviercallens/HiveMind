# E-X4-GWAYA-E2E: result of the development split (27 December 2026)

Protocol: `docs/E_X4_GWAYA_E2E_PREREGISTRATION.md`. Receipt: `artifacts/experiments/E_X4_GWAYA_E2E_DEV_2026-12-27.json`
(file SHA-256 `ad4f2681e3a39a3ca7d7287d7ae5f4ce3e8358cabe2f4c30e89ffbfa8e069abc`).

**This is the development split (81 problems), not the test split.** The 162 test problems were not touched, and nothing below is a
decision to release. The harness verdict is `INCONCLUSIVE` for arms S and T and `NOT_RUN` for arm U.

## What was compared

- **R**: three small models tried in order (Qwen2.5-Coder 1.5b, 3b, 7b). An answer is accepted when it passes the visible test.
- **S**: the same, then the GWAYA judge asks the accepting model for a second answer and accepts only if both answers behave the same on generated inputs.
- **T**: S plus the router. **U**: T plus promoted adapters.

"Correct" means that the hidden tests pass.

## Numbers (81 problems)

| | R | S |
|---|---|---|
| Accepted | 74 | 56 |
| Accepted and correct | 66 (81.5 %, 95 % interval 71.7 to 88.4) | 52 (64.2 %, 53.3 to 73.8) |
| Accepted and wrong | 8 of 74 (10.8 %, 5.6 to 19.9) | 4 of 56 (7.1 %, 2.8 to 17.0) |
| Model time on the GPU | 643 s | 793 s |

- **Correct answers kept by the judge:** 52 of 66, that is 0.79 (paired bootstrap 0.69 to 0.88). The proposed rule asks for a lower bound of at least 0.80.
- **Wrong accepted answers removed by the judge:** 4 of 8. The change in the rate of wrong accepted answers is −3.7 points (−9.3 to +0.8), so it is compatible with no change.
- **T** equals S: no adapter is promoted, and there was no domain problem to test the router on. **U** was not run for the same reason.
- One development problem (`mbpp-217`) has the same text as a problem of the MBPP training split. Without it: R 73 accepted, 66 correct, 7 wrong; S 55 accepted, 52 correct, 3 wrong.

## Why the judge refused 14 correct answers

| Reason | Correct answers refused | Wrong answers refused |
|---|---|---|
| The two answers give different outputs | 7 | 2 |
| One of the two raises an error | 2 | 0 |
| No second answer passed the visible test | 5 | 2 |

Ten of the 14 came from the 1.5b model, which had 48 correct answers, two from the 3b (of 7) and two from the 7b (of 11).

## Reading

- On these 81 problems the judge halves the wrong accepted answers and loses one correct answer in five. If the test split behaved like this,
  the rule on kept answers would fail.
- The number of accepted answers needed for a decision (100) cannot be reached with 81 problems. The test split could reach it: 56 of 81 gives about 112 of 162.
- 81 problems are too few to tell a real improvement in wrong answers from chance.
- The base models may have seen MBPP during pre-training, so only the difference between arms means something.

## What follows

1. **The test split stays closed** until the judge is improved on development data. It can be scored only once.
2. The first candidate is the arm **S2** listed as an open choice in section 8 of the protocol: when the judge refuses an answer, go on to the
   next larger model and do not stop. It has to be registered before it is run on the development split.
3. The thresholds marked PROPOSAL in the protocol are still the owner's to set, before the first test run.

## Conditions

- Code: commit `9bdd684d`, clean tree. Tesla T4, 13:10 to 13:36 UTC. Free GPU memory never went below 9,861 MiB.
- A first attempt stopped before any problem was scored, because a Python package was missing. The run was then made with another interpreter. The code and settings were the same.
- The counts above were recomputed from the raw rows of the receipt, and the seal of the receipt was checked.
