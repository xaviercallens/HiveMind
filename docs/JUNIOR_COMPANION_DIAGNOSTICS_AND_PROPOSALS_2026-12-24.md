# Junior companion: diagnostics D1–D2, what we learned, improvements and proposals (24 Dec 2026)

Everything here is **reported only**: post hoc, on the 80 requests that the three first-test runs already used. No verdict,
threshold or rule changes (definitions: `docs/E_JUNIOR_COMPANION_FIRST_TEST_PREREGISTRATION.md`, "Diagnostics D1–D2", written
before the replay). Receipts: `artifacts/experiments/E_JUNIOR_JUDGE_REPLAY_2026-12-24.json` (sha256 `ebaf427d…a58af6`),
the full tables in `docs/JUNIOR_JUDGE_REPLAY_ANALYSIS_2026-12-24.md`, and the three run receipts `E_JUNIOR_FIRST_TEST_*`.

## D1. Why does GWAYA escalate? (CPU, from the stored GWAYA rows)

GWAYA keeps the first candidate that passes the visible assert, then asks for a second, different candidate that agrees with it
on generated inputs (differential testing). Without that agreement the answer is only AUDITED and the request is escalated.

| Run | First candidate correct (hidden asserts) | VERIFIED correct / wrong | AUDITED but correct | AUDITED and wrong | No draw passes the visible assert |
|---|---|---|---|---|---|
| Quantum run 1 (512 tokens) | 20 / 40 | 13 / 2 | 7 | 5 | 13 |
| Quantum run 2 (2048 tokens) | **29 / 40** | 16 / 1 | **13** | 8 | 2 |
| Bio (2048 tokens) | **38 / 40** | 28 / 1 | **10** | 1 | 0 |

Reasons for AUDITED, as correct / wrong:

| Reason | Quantum run 2 | Bio |
|---|---|---|
| No second distinct candidate (the 3 extra draws fail the visible assert) | 5 / 2 | 1 / 0 |
| The two candidates give different outputs | 4 / 2 | 0 / 1 |
| One of the two raises on the generated inputs | 2 / 3 | 3 / 0 |
| The tester cannot read the visible assert (tolerance-style asserts) | 0 / 0 | 5 / 0 |
| Too few usable generated inputs | 1 / 1 | 1 / 0 |
| Timeout | 1 / 0 | 0 / 0 |

- The generator (qwen3.5:9b) already writes a correct first answer for 72 % of the quantum and 95 % of the bio requests. GWAYA
  certifies 16 and 28 of them. **Coverage is lost in the agreement layer, not in generation.**
- The agreement layer earns its keep: accepting every candidate that passes the visible assert would give 9 wrong of 38
  (23.7 %) in quantum and 2 of 40 (5.0 %) in bio.
- In-domain training of the generator stays relevant for quantum **accuracy**: the first candidate is wrong or missing for 11 of
  40 quantum requests, against 2 of 40 in bio.

## D2. Judge replay with the serving cap at 1024 tokens (T4, 24 Dec 13:16–13:20 UTC)

105 stored candidates (27 + 38 + 40) were scored again by the two DPO v4 judges with no 512-token serving cap (the scorer itself
stops at 1024; 4 quantum candidates are longer and were refused).

- **It fits on the T4.** A 1,012-token probe was scored: judge peak 7,445 MiB, lowest free VRAM 7,467 MiB (floor 4,300). Load
  148 s; 0.56 s per candidate on average. The 25 inputs scored twice gave identical scores; the replay reproduced every junior
  answer and every veto of the real runs.
- **Cap at 1024, same rule:** the six answers vetoed for length are all kept on their score.
  Bio: 26 → 29 junior answers, 28 correct, 1 wrong (3.4 %). Quantum run 2: 14 → 17, 16 correct, 1 wrong (5.9 %).
  The bio answer `jb_hwe_chi_square` (GWAYA's only false accept in bio) gets a good score (−1.82 against a threshold of −5.62):
  the judge does not catch it.
- **The judge never filters a VERIFIED answer.** Every VERIFIED candidate of the three runs scores above every calibrated
  threshold (0.60, 0.70 or 0.80 precision). The thresholds come from the near-miss benchmark; real junior answers score higher.
- **The judge does not rescue AUDITED answers.** Among AUDITED candidates its score separates correct from wrong weakly: AUROC
  0.586 in quantum run 2 (13 correct, 8 wrong, 4 too long), 0.714 in run 1 (7 and 5), too few wrong items in bio. Accepting
  AUDITED answers above the threshold would give 31 answers with 7 wrong (22.6 %) in quantum run 2.
- Limit: no inner-validation item is longer than 512 tokens, so scores of longer candidates extrapolate in length.

## What we learned

1. The junior's results rest on GWAYA and the hidden tests. As calibrated today, the JEPA-X² judge ranks but does not filter.
2. The judge was calibrated on a different distribution (benchmark near-misses) from the one it serves (answers that already
   passed GWAYA's visible test). It needs labelled **real junior candidates** to be calibrated or trained usefully.
3. The 512-token generation limit (run 1) and the 512-token judge cap (bio, run 2) were both pure losses of coverage.
4. The largest reachable gain is in GWAYA's agreement layer: 13 quantum and 10 bio answers were correct and not certified.
5. Rust part B is NOT_MET and Lean part B is a small gain with a weak top-10 % filter: outside quantum and bio the judge is not
   ready; the GWAYA verifier (Lean A, Rust A, both MET) is the usable part.

## Improvements and proposals

Each one needs its own pre-registration with modest thresholds, and a test on **fresh requests** (the 80 are used).

| # | Proposal | Expected effect (from D1–D2) | Risk / guard |
|---|---|---|---|
| P1 | Serve the judge with a 1024-token cap (`--judge-serve-cap 1024`, already implemented, default unchanged) | +3 answers per domain on these runs (+7.5 points of coverage) | No safety gain; scores above 512 tokens extrapolate |
| P2a | Differential tester: read tolerance-style and structured visible asserts | Bio: up to +6 certified answers (6 correct, 0 wrong in these categories); can be replayed on CPU from the stored candidates | None expected: the agreement check still runs |
| P2b | Second candidate: more extra draws, or a repair round, when the 3 extra draws fail | Quantum: up to +5 (5 correct, 2 wrong at stake) | A wrong first answer needs an agreeing wrong second one to pass |
| P2c | Generated inputs limited to the valid domain; 2-of-3 majority agreement | Quantum 2–6, bio 3 | Must keep the false-verified rate ≤ 10 % (v3b guard) |
| P3 | Judge trained and calibrated on labelled real junior candidates (GWAYA-accepted answers with hidden verdicts) | Makes the judge able to veto on score; today it cannot | Needs a few hundred labelled real candidates: the PR loops below produce them |
| P4 | Generator: in-domain training for quantum by distillation of frontier corrections (owner, 24 Dec) | Targets the 11 of 40 quantum requests with a wrong or missing first answer | Confirm on fresh requests, modest threshold (+5 points of first-answer correctness) |
| P5 | Rust judge: more training clusters, early stopping on inner-val, seed aggregation declared in advance | Rust B was NOT_MET with one seed of three improving | Do not deploy the current adapter |
| P6 | Keep every draw (rejected ones too) in the receipts | Makes diagnostics and training data free | Receipt size |
| P7 | Junior test v2: 40 + 40 new requests, cap 1024, P2a in place | Measures the coverage gain cleanly; thresholds as in Amendment 4 | Scored once |
| P8 | Closed loops of 100 simple PRs on the owner's recent repos (owner, 24 Dec): junior answers, frontier guides, verifies and corrects; retrain after each loop | Target 10 % direct success, 20 % after correction; gain re-evaluated against a 5-point threshold; the labelled data feed P3 and P4 | Plan and pre-registration to be written before the first loop |

Until P3 is done: use the judge for ranking only, and never to accept an AUDITED answer.
