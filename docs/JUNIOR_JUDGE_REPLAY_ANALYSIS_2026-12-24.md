# Judge replay (Diagnostic D2): reported only, no verdict

* Reported only: post hoc, on requests the three runs already used. No verdict, threshold or rule changes.
* Scores of candidates over 512 tokens extrapolate in length: no inner-validation item is longer than 512 tokens.
* wrong = fails the hidden verdict (all hidden asserts together), the original false-accept definition; the Amendment 4 CORRECTABLE class is not computed for candidates the runs did not hand out.
* An AUROC with a class under 5 scored items is flagged 'too few'.

## bio (bio; run threshold p070 = -5.620)

40 candidates, 40 scored, 0 over 1024 tokens (refused), 0 missing. Tokens: max 570, 4 over 512.

### (a) Candidates of 513–1024 tokens

| request | GWAYA | real run | tokens | score | kept on score | hidden |
|---|---|---|---|---|---|---|
| `jb_needleman_wunsch_score` | VERIFIED | judge_veto | 527 | -2.393 | kept | correct |
| `jb_hwe_chi_square` | VERIFIED | judge_veto | 570 | -1.822 | kept | wrong |
| `jb_ic50_interpolate` | AUDITED | gwaya_rejected | 560 | -3.095 | kept | correct |
| `jb_tm_basic_long_oligo` | VERIFIED | judge_veto | 534 | -4.056 | kept | correct |

Length-cap vetoes of the run: 3; scored here 3; kept on score 3 (2 correct, 1 wrong).

### (b) Judge score against the hidden verdict, by GWAYA status

| GWAYA | correct | wrong | not scored | AUROC | note | kept at each threshold (correct / wrong) |
|---|---|---|---|---|---|---|
| AUDITED | 10 | 1 | 0 | 0.600 | too few: 10 correct and 1 wrong scored, a class has fewer than 5 items | p060: 10 / 1; p070*: 10 / 1 |
| VERIFIED | 28 | 1 | 0 | 0.250 | too few: 28 correct and 1 wrong scored, a class has fewer than 5 items | p060: 28 / 1; p070*: 28 / 1 |

`*` = the threshold the run used.

### (c) What-if, run threshold, 40 requests

| policy | junior answers | correct | wrong | wrong rate | Wilson 95 % |
|---|---|---|---|---|---|
| real_run | 26 | 26 | 0 | 0.0 % | 0.0–12.9 % |
| cap1024_verified_only | 29 | 28 | 1 | 3.4 % | 0.6–17.2 % |
| cap1024_judge_on_verified_and_audited | 40 | 38 | 2 | 5.0 % | 1.4–16.5 % |
| verified_alone_or_audited_judged | 40 | 38 | 2 | 5.0 % | 1.4–16.5 % |

* `real_run`: as scored: VERIFIED and judge score >= threshold, serve cap 512
* `cap1024_verified_only`: VERIFIED and judge score >= threshold, serve cap 1024 (the run's own rule with the cap raised)
* `cap1024_judge_on_verified_and_audited`: VERIFIED or AUDITED, and judge score >= threshold, serve cap 1024 (the run's rule extended to AUDITED candidates)
* `verified_alone_or_audited_judged`: VERIFIED (GWAYA alone: no judge, any length), or AUDITED and judge score >= threshold (serve cap 1024)

Replay against the run: 26 junior answers, not reproduced []; 3 vetoes, not reproduced [], token counts differing [].

## quantum_run1 (quantum; run threshold p060 = -5.256)

27 candidates, 27 scored, 0 over 1024 tokens (refused), 0 missing. Tokens: max 601, 4 over 512.

### (a) Candidates of 513–1024 tokens

| request | GWAYA | real run | tokens | score | kept on score | hidden |
|---|---|---|---|---|---|---|
| `jq_single_qubit_state` | AUDITED | gwaya_rejected | 591 | -1.865 | kept | correct |
| `jq_probabilities_little_endian` | AUDITED | gwaya_rejected | 518 | -3.127 | kept | correct |
| `jq_hadamard_conjugation` | AUDITED | gwaya_rejected | 544 | -3.050 | kept | wrong |
| `jq_ising_basis_energy` | AUDITED | gwaya_rejected | 601 | -2.156 | kept | correct |

Length-cap vetoes of the run: 0; scored here 0; kept on score 0 (0 correct, 0 wrong).

### (b) Judge score against the hidden verdict, by GWAYA status

| GWAYA | correct | wrong | not scored | AUROC | note | kept at each threshold (correct / wrong) |
|---|---|---|---|---|---|---|
| AUDITED | 7 | 5 | 0 | 0.714 |  | p060*: 7 / 5; p070: 7 / 5; p080: 5 / 4 |
| VERIFIED | 13 | 2 | 0 | 0.731 | too few: 13 correct and 2 wrong scored, a class has fewer than 5 items | p060*: 13 / 2; p070: 13 / 2; p080: 13 / 2 |

`*` = the threshold the run used.

### (c) What-if, run threshold, 40 requests

| policy | junior answers | correct | wrong | wrong rate | Wilson 95 % |
|---|---|---|---|---|---|
| real_run | 15 | 13 | 2 | 13.3 % | 3.7–37.9 % |
| cap1024_verified_only | 15 | 13 | 2 | 13.3 % | 3.7–37.9 % |
| cap1024_judge_on_verified_and_audited | 27 | 20 | 7 | 25.9 % | 13.2–44.7 % |
| verified_alone_or_audited_judged | 27 | 20 | 7 | 25.9 % | 13.2–44.7 % |

* `real_run`: as scored: VERIFIED and judge score >= threshold, serve cap 512
* `cap1024_verified_only`: VERIFIED and judge score >= threshold, serve cap 1024 (the run's own rule with the cap raised)
* `cap1024_judge_on_verified_and_audited`: VERIFIED or AUDITED, and judge score >= threshold, serve cap 1024 (the run's rule extended to AUDITED candidates)
* `verified_alone_or_audited_judged`: VERIFIED (GWAYA alone: no judge, any length), or AUDITED and judge score >= threshold (serve cap 1024)

Replay against the run: 15 junior answers, not reproduced []; 0 vetoes, not reproduced [], token counts differing [].

## quantum_run2 (quantum; run threshold p080 = -3.058)

38 candidates, 34 scored, 4 over 1024 tokens (refused), 0 missing. Tokens: max 1437, 15 over 512.

### (a) Candidates of 513–1024 tokens

| request | GWAYA | real run | tokens | score | kept on score | hidden |
|---|---|---|---|---|---|---|
| `jq_single_qubit_state` | AUDITED | gwaya_rejected | 985 | -1.941 | kept | correct |
| `jq_ramsey_p1` | VERIFIED | judge_veto | 716 | -2.774 | kept | correct |
| `jq_probabilities_little_endian` | AUDITED | gwaya_rejected | 518 | -3.127 | vetoed | correct |
| `jq_pauli_product_phase` | AUDITED | gwaya_rejected | 855 | -1.727 | kept | correct |
| `jq_cnot_conjugation` | AUDITED | gwaya_rejected | 664 | -2.544 | kept | wrong |
| `jq_hadamard_conjugation` | AUDITED | gwaya_rejected | 544 | -3.050 | kept | wrong |
| `jq_rotated_surface_counts` | AUDITED | gwaya_rejected | 813 | -2.952 | kept | correct |
| `jq_dephasing_channel` | VERIFIED | judge_veto | 667 | -1.669 | kept | correct |
| `jq_ising_basis_energy` | AUDITED | gwaya_rejected | 601 | -2.156 | kept | correct |
| `jq_entanglement_entropy_2q` | AUDITED | gwaya_rejected | 914 | -1.833 | kept | wrong |
| `jq_required_code_distance` | VERIFIED | judge_veto | 911 | -2.371 | kept | correct |

Length-cap vetoes of the run: 3; scored here 3; kept on score 3 (3 correct, 0 wrong).

### (b) Judge score against the hidden verdict, by GWAYA status

| GWAYA | correct | wrong | not scored | AUROC | note | kept at each threshold (correct / wrong) |
|---|---|---|---|---|---|---|
| AUDITED | 13 | 8 | 4 | 0.586 |  | p060: 10 / 7; p070: 10 / 7; p080*: 8 / 6 |
| VERIFIED | 16 | 1 | 0 | 0.812 | too few: 16 correct and 1 wrong scored, a class has fewer than 5 items | p060: 16 / 1; p070: 16 / 1; p080*: 16 / 1 |

`*` = the threshold the run used.

### (c) What-if, run threshold, 40 requests

| policy | junior answers | correct | wrong | wrong rate | Wilson 95 % |
|---|---|---|---|---|---|
| real_run | 14 | 13 | 1 | 7.1 % | 1.3–31.5 % |
| cap1024_verified_only | 17 | 16 | 1 | 5.9 % | 1.0–27.0 % |
| cap1024_judge_on_verified_and_audited | 31 | 24 | 7 | 22.6 % | 11.4–39.8 % |
| verified_alone_or_audited_judged | 31 | 24 | 7 | 22.6 % | 11.4–39.8 % |

* `real_run`: as scored: VERIFIED and judge score >= threshold, serve cap 512
* `cap1024_verified_only`: VERIFIED and judge score >= threshold, serve cap 1024 (the run's own rule with the cap raised)
* `cap1024_judge_on_verified_and_audited`: VERIFIED or AUDITED, and judge score >= threshold, serve cap 1024 (the run's rule extended to AUDITED candidates)
* `verified_alone_or_audited_judged`: VERIFIED (GWAYA alone: no judge, any length), or AUDITED and judge score >= threshold (serve cap 1024)

Replay against the run: 14 junior answers, not reproduced []; 3 vetoes, not reproduced [], token counts differing [].

Identical inputs scored more than once: 25; largest score difference 0.000000.

