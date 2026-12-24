# E-JUNIOR-1: first test of the junior companion on new quantum and bio requests (pre-registration, DRAFT)

Status: **DRAFT, not run.** Owner approval of the preparation and of the T4 measurement: 23 Dec 2026 ("lance la préparation et
la mesure après 16:11"). The test itself runs once, after the conditions of §6 hold and after the owner's go.
Plan: `docs/JUNIOR_COMPANION_T4_INTEGRATION_PLAN.md`. Runner: `scripts/junior_companion_first_test.py`.

## 1. Question

On requests the junior has never seen, how many does it handle alone with an answer that is correct,
how often is an answer it hands out wrong, and what does each request cost in time on the single T4?

## 2. System under test (frozen)

* **Generator / verifier:** `qwen3.5:9b` through Ollama, `think: false`, `num_gpu` 999, ctx 4096 (owner decision of 23 Dec).
  GWAYA-Lite exactly as in GWAYA v3b: the E16 loop (k = 3 samples, 3 repair rounds, visible assert in the sandbox
  `e15_gate`, ZeroStubAudit on), then judge A (`need` = 1 further distinct accepted candidate must agree, differential check).
  The code is the v3b runner's `v2.verify_arm`, imported, not edited.
* **Judges:** JEPA-X² DPO v4 adapters on NF4 `Qwen/Qwen2.5-Coder-7B-Instruct`, one process, one adapter active at a time.
  Quantum: seed 3 (registry `E_JEPAX2_DPO_V4_QUANTUM_ADAPTER_REGISTRY_2026-12-23.json`).
  Bio: seed 1 (registry `E_JEPAX2_DPO_V4_BIO_ADAPTER_REGISTRY_2026-12-23.json`).
  Seeds chosen by the inner-validation rule only.
  Score = `completion_mean_logp`, the evaluated scorer (max_len 1024, truncation refused). A candidate over 512 tokens
  (judge prompt + code) is refused and escalates.
  **Judge prompt** (`junior_companion_backends.judge_prompt`) follows the template of the DPO v4 data (`val_pairs.jsonl`,
  task banks): the request, then ```` ```python ````, then the `def` line of the requested function (signature only; the
  request already states it). The score is conditioned on this text, as in training and in the inner-val calibration.
* **Thresholds:** one per domain, fitted **only on that adapter's inner-validation split** by `calibrate_threshold`.
  It takes the smallest threshold whose accepted set reaches precision 0.90, needing ≥ 48 items, ≥ 12 clusters and ≥ 10 accepted.
  A domain stays **uncalibrated** in two cases:
  * no threshold qualifies;
  * the served adapter does not reproduce its receipt's inner-val AUROC within 0.02.

  An uncalibrated in-domain judge abstains, and the task escalates. Fitted by `scripts/junior_companion_t4_measure.py`, phase (d), sealed receipts.
* **Decision flow** (`JuniorCompanionT4`, unchanged policy):
  * no GWAYA-VERIFIED candidate → frontier;
  * VERIFIED and the judge's best score ≥ threshold → **junior answers**;
  * below the threshold → veto → frontier;
  * judge uncalibrated or unavailable → frontier;
  * outside the judges' domains → GWAYA alone (owner decision). This branch does not occur here: every request is quantum or bio.
* **Routing:** the request's **declared** domain. The JX-H4 router's choice is recorded for each request and reported, never used.
* **Frontier:** a stub that records the escalation. **No frontier model is called in this test.**
* **Batches** of 20 requests: one generator load per batch, then one judge load. Both T4 leases, a floor of ≥ 4,300 MiB free, never evicting a foreign model.

## 3. Request set (frozen before any run)

File: `artifacts/experiments/E_JUNIOR_FIRST_TEST_REQUESTS_2026-12-23.json` (sha256 in the `.sha256` file next to it; §9).
Built by `scripts/build_junior_first_test_requests.py` from `scripts/junior_first_test_tasks_{quantum,bio}.py`.

* **Quantum:** small tasks derived from the owner's repository `xaviercallens/SocrateAI-Scientific-QuantumComputing`
  (branch `worktree-qc-stream1-prep`, commit in the file; source path per task), owner instruction of 23 Dec.
* **Bio:** new small tasks written on 23 Dec (sequence analysis, genomics statistics, population genetics, kinetics, pharmacology, ecology).
* **Oracle:** hidden asserts, at least 6 per task. Expected values come from the reference solution. Where a library exists,
  they are cross-checked at build time against Qiskit, Stim or QuTiP (quantum) and Biopython, SciPy or NumPy (bio). The result is recorded per task.
* **Controls, run in the GWAYA sandbox itself.** The reference passes the visible and all hidden asserts. A realistic near-miss
  (`wrong_code`) fails at least one hidden assert. Whether the near-miss passes the visible assert is recorded: that is the
  false-accept trap. A task failing a control is dropped and listed.
* **Never seen.** A task is dropped (and listed) if any of the following holds:
  * its id or function name is defined in DPO v4's `candidates_v3` (train, val, held-out, both domains), in the domain task
    banks, in the GWAYA v3/v3b HumanEval split, or in the QC repo's `quantumlm_loop` tasks/shards;
  * its prompt or its reference code has a 5-gram shingle Jaccard ≥ 0.70 with any text there.

  The maximum similarities are reported.
* **Scope limit (stated):** the GWAYA sandbox runs `/usr/bin/python3 -I -S`, with no NumPy, Qiskit, Stim or Biopython. Every
  request therefore asks for **standard-library Python**. The DPO v4 judges were trained and gated on library-style code
  (Qiskit / Stim / QuTiP, NumPy-based bio). These requests are a **distribution shift for the judges**, and part of what this test measures.

## 4. Metrics (all reported overall and per domain)

* **JACS** (junior accepted-correct share) = requests the junior answered with an answer that passes all hidden asserts, over all requests. Wilson 95 % interval.
* **Junior false-accept rate** = junior answers failing a hidden assert, over junior answers. Wilson 95 % interval.
* **Escalated share** = requests sent to the frontier stub, with the reasons (`gwaya_rejected`, `judge_veto`, `judge_abstain_*`, `junior_unavailable`).
* **Latency per request**: wall time of generation + GWAYA, plus the batch's loads and judge phase amortised over its requests. Mean, median, max.
* **Control (reported, not gating):** GWAYA alone on the same rows. This is what the junior would have answered without the
  judges (VERIFIED count, false among them, JACS). The difference shows what the judges' vetoes cost and save.
* Judge refusals (over 512 tokens), the router's choices, and min free VRAM per batch.

## 5. Decision rule (modest, fixed now)

* **PASS** iff JACS ≥ **0.20** and junior false-accept ≤ **0.10** (the owner's guard), with ≥ 10 junior answers. Point estimates decide; the Wilson bounds are reported next to them.
* **FAIL** if either threshold is missed with ≥ 10 junior answers.
* **INCONCLUSIVE** if the junior answers fewer than 10 requests.
* **ABORTED** if the run did not finish (hard stop), or if any batch hit an infrastructure error (lease lost, floor, Ollama or
  judge failure). Those batches escalate for reasons unrelated to the junior. Metrics are then reported as report-only, and the
  run stops starting new batches. An aborted run is not re-run without a new owner decision.
* Scored **once**; no threshold, prompt, task or seed is changed after the first look at any outcome.

With about 80 requests, the Wilson half-width at 20 % is about ±9 points.
This first test can show that the junior is useful or clearly not useful. It cannot tell, say, 15 % from 25 % apart.

## 6. Conditions before the run

1. The T4 measurement (`junior-t4-measure` unit) receipt is sealed and **COMPLETE**:
   * judge peak VRAM measured;
   * three swap cycles back to ≥ 14,000 MiB free;
   * min free ≥ 4,300 MiB.
2. Both calibration receipts are sealed. Their hashes and status (CALIBRATED / UNCALIBRATED) are committed in an amendment to this file **before** the run.
3. The request file has its frozen sha256.
4. Owner go, with a hard stop. The runner refuses otherwise.

## 7. Known limitations

* **Owner decision needed before the go.** The bio judge may come out UNCALIBRATED: its inner-val set is 88 items in 12
  clusters, inner AUROC ≈ 0.68, at the calibration minimums. Reaching precision 0.90 with ≥ 10 accepted items may be
  impossible. Under the current policy, an uncalibrated in-domain judge escalates, so all 40 bio requests would go to the
  frontier. PASS would then need JACS ≈ 40 % on the quantum half alone. The alternative is GWAYA-alone for an uncalibrated
  domain, which the policy does not allow today. The choice belongs to the owner, before the run, after reading the calibration receipts.
* **Inner-val precision does not transfer to deployment.** Inner-val pairs are reference code against near-miss mutations,
  about 50 % positive. Here the judges see GWAYA-VERIFIED candidates, most of them already correct. The deployed veto rate is
  measured here, not predicted.
* **Hidden asserts are finite.** "Correct" means passing them. A wrong answer that passes all of them counts as correct.
* **Authorship.** The tasks, their reference solutions and the near-misses were written by AI agents in the same session that
  built the runner. The library cross-checks and the sandboxed controls are the independent part. The owner may review the
  frozen file before the go.
* **One generation path per request** (the v3b loop), one T4, no real Hermes traffic. Frontier quality is not measured.
* **Small n**: see §5.

## 8. Outputs

* A sealed receipt: per-request outcome, hidden correctness, GWAYA rows, latency, batch VRAM, calibrations used, request-set sha256, measurement receipt sha256.
* A short report with the metrics of §4 and the decision of §5.

## 9. Frozen request set

Frozen 23 Dec 2026 by `scripts/build_junior_first_test_requests.py` (exclusive create; never edited afterwards):

* file sha256 **`628ed626e9c7b317e3604fa0b57a53e899cc48f6bef02bf55e5b9c331998fb8c`**; ids sha256 `fd12d6f3d3cd2dd89ed95efdae20a5ff3f35dad2dd28a8d43a9c2ff7bf95871c`;
* **80 requests: 40 quantum, 40 bio. None was dropped.**
* Quantum sources: QC repo commit `8180e95ffbe7992ec92ebd86becf387462ab0d64`, under `solvers/`:
  * `alice_bob_sdk_tutorials` (23 tasks);
  * `four_domain_algorithms` (8);
  * `cat_noise_models` (3);
  * `qiskit_floor_callback` (2);
  * `error_benchmark` (3);
  * `kickmix_kaggle_benchmarks` (1).
* Library cross-checks:
  * quantum: 36 of 40 (Qiskit 13, Stim 11, QuTiP 9, NumPy 1, the repo's own functions 2), run in a separate oracle venv with qiskit 2.6.3, stim 1.16.0 and qutip 5.2.3;
  * bio: 24 of 40 (SciPy / NumPy; Biopython is not installed).
* Controls in the GWAYA sandbox:
  * all 80 references pass all their hidden asserts;
  * all 80 near-misses fail at least one hidden assert;
  * all 80 near-misses **pass the visible assert**: every task carries a visible-test trap.
* Overlap against 7,318 texts (candidates_v3 both domains, task banks, HumanEval v3 split, QC repo `quantumlm_loop` tasks and shards):
  * maximum prompt Jaccard 0.146;
  * maximum code Jaccard 0.181 (limit 0.70);
  * no id or function-name collision.
* Tokens (prompt + reference, judge tokenizer): maximum 345, so none is over the 512 cap.

## Amendment (23 Dec 2026, before any run)
Owner decision: an UNCALIBRATED bio judge does not escalate; bio requests are accepted on GWAYA verification alone (`accept_gwaya_alone_when_uncalibrated = {"bio"}`). Guard and metrics unchanged; bio false-accepts are counted against the 10 % guard like any junior answer.

## Amendment 2 (23 Dec 2026, after the T4 measurement, before any first-test run)
The measurement (run 20261223T161119) reproduced both judges' inner-validation AUROC exactly (quantum 0.766, bio 0.678), but no threshold reached the drafted precision 0.90, so both judges were UNCALIBRATED. Owner decision: **target precision 0.60, each domain calibrated separately**, from the same sealed inner-validation scores (no new data, CPU only, `scripts/junior_recalibrate_judges.py`). Result: quantum threshold −5.256 (accepts 95 of 126 inner-val items, precision 0.60, base rate 0.50); bio threshold −6.748 (accepts 55 of 88, precision 0.60). Note: with a 0.50 base rate, 0.60 is a light filter. The bio GWAYA-alone rule (Amendment 1) only applies if the bio judge is uncalibrated, which is no longer the case. Guard (junior false-accept ≤ 10 %) and all metrics unchanged.

## Amendment 3 (23 Dec 2026, before any run)
Owner decision: **launch the test one domain at a time** (quantum, then bio), each scored once with its own sealed receipt (`--domain quantum|bio`). Rules, calibrations (precision 0.60, Amendment 2), guard and metrics unchanged; the overall figures are the union of the two receipts.

## Amendment 4 (23 Dec 2026, written 21:05–21:20 UTC; after the first quantum run, before the bio run and before the second quantum run)

The first quantum run is done and stays scored under the rules above. Receipt `junior_first_test_quantum.json` (sha256 `e23b0bce…`): **FAIL**. The junior handled 15 of 40 requests, 13 correct (JACS 0.325) and 2 wrong (false-accept 13.3 % > 10 %). 25 requests escalated because GWAYA rejected every candidate, and the judge (p060) never vetoed. This verdict is **not** relabelled.

**Diagnosis.** That run generated with `num_predict` 512, the v3b/stage A loop's own limit. 91 of 155 generation calls stopped on the length limit. 88 of those were in the 25 escalated requests, and in 12 requests every draw was cut. Truncated code is code that GWAYA rejects.

The owner's decisions below apply to the bio run and to every later run, including a second quantum run.

1. **Modest thresholds** (owner, ~20:50 UTC: « seuils plus modestes, considérant que même traité avec erreur c'est utile pour le senior frontier »). A wrong but correctable junior answer still helps the frontier. Each junior answer gets one of three classes:
   * **CORRECT**: passes the hidden verdict, i.e. all hidden asserts together, as before.
   * **CORRECTABLE**: fails the hidden verdict, but passes the visible assert *and* at least 50 % of the hidden asserts, each hidden assert run alone in the same GWAYA sandbox call (`e15_gate.gate(code, [assert], setup, 10 s, 2048 MB, audit on)`). The visible assert is one of the hidden asserts in all 80 tasks, so it counts toward the 50 %: with 7 asserts, 4 must pass. The test is in integers: 2 × passed ≥ number of asserts.
   * **WRONG**: everything else. An answer with no per-assert data also counts as WRONG (fail closed).

   **New decision rule.** PASS iff (correct + correctable) / n ≥ 0.20 **and** wrong / junior answers ≤ 0.20, with ≥ 10 junior answers; otherwise FAIL, and fewer than 10 junior answers gives INCONCLUSIVE. The comparisons use exact fractions. The original figures (JACS, false-accept) and the original rule's decision are still reported, as `decision_original_rule`. The per-assert split runs on CPU, after every GPU phase, for junior answers only.
2. **Judge precision per domain** (owner, ~20:50 UTC: « augmente le juge à 80 % pour les prochains »; then ~21:00 UTC: 0.80 is too high for the bio judge, so bio uses 0.70). The thresholds come from the same sealed inner-validation scores of measurement run `run_20261223T161119` (CPU, `scripts/junior_recalibrate_judges.py --target 0.80` and `--target 0.70`, which refuses to overwrite). The runner's default is `--calibration-tag quantum=p080,bio=p070`.

   | receipt | status | threshold | accepted / items | precision | receipt sha256 |
   |---|---|---|---|---|---|
   | `junior_judge_calibration_quantum_p080.json` | **CALIBRATED** (used) | −3.058 | 28 / 126 | 0.821 | `96b2b5ad99e7a301b2d2a546e890bea6931bb6170ed74caa40fb5bf48519716d` |
   | `junior_judge_calibration_bio_p070.json` | **CALIBRATED** (used) | −5.620 | 34 / 88 | 0.706 | `f2dd23bc4e639a1f5a5fe9daf8272a8e95774ac01cbf59322c7f2515a5adce5c` |
   | `junior_judge_calibration_bio_p080.json` | UNCALIBRATED (not used) | – | – | – | `7864d1d173bd46727e6aa9d747463244911712fd5aee07618274b83bf5261cd4` |
   | `junior_judge_calibration_quantum_p070.json` | CALIBRATED (not used) | −4.153 | 61 / 126 | 0.705 | `71e40729ac91d74be81ff4d3348cba147bcd5674f92e9eeb151c8e5f7a2c56af` |

   The bio judge is calibrated, so the Amendment 1 fallback (GWAYA alone for an uncalibrated bio judge) does not trigger. The code is kept as the fallback.
3. **Generation limit** (owner: first 1024 at ~20:50 UTC, then ~21:10 UTC « améliore la limite »: **2048**). `num_predict` is 2048 for the bio run and later runs; the runner option is `--num-predict`, default 2048. Context stays 4096, and prompts are at most about 350 tokens. Nothing else in the request changes: `think: false`, seeds, temperatures and the loop are as before. The first quantum run used 512. Each receipt now records, per domain, the number of generation calls, of length stops, and of requests where every draw was cut, so we can see whether 2048 is enough.
4. **Second quantum run** (owner, ~21:10 UTC: « refais plus tard les tests quantiques »). A new, separate run, scored once, with its own receipt `junior_first_test_quantum_run2.json` (`--run-tag run2`). It runs under the rules of this amendment: three classes, modest rule, judge p080, num_predict 2048. The first quantum receipt and its FAIL stay as they are. It starts after the bio run, only when the shared GPU lease is free and no Ollama model is resident. It never preempts the Lean/Rust chain. Hard stop: start + 2 h. Give-up time: 25 Dec 06:00 UTC.
5. **A run that never started writes no receipt.** If nothing was generated in the first batch (lease refused, foreign model or VRAM floor at the start), the runner writes no receipt and exits 75. The launcher may then wait and retry, as the T4 measurement harness does. A run that generated anything is scored once, as before.

**Reported only, no verdict change: the first quantum run under the three classes.** The per-assert split was recomputed on CPU from the code of the 15 junior answers in the receipt, in the same sandbox. The 13 CORRECT answers pass every assert, and the whole-set re-check agrees.
* `jq_swap_test_p0` passes the visible assert and 3 of 6 hidden asserts: **CORRECTABLE**.
* `jq_depolarized_bloch` passes the visible assert but only 2 of 6 hidden asserts: **WRONG**.
* Split: 13 / 1 / 1. Useful 14 / 40 = 0.35, wrong 1 / 15 = 6.7 %. That would pass the Amendment 4 rule.
* This is information only. That run was registered under the original rule, generated with 512 and used the p060 judge, and its verdict stays **FAIL**.

**Known effect, unchanged by this amendment.** The judge's serving cap of 512 tokens (judge prompt + code) is unchanged. With `num_predict` 2048, longer candidates can now reach a *calibrated* judge. Such a candidate is refused, gets score −∞, is vetoed, and escalates. The receipt counts these under `judge_refusals`.

## Diagnostics D1–D2 (24 Dec 2026, written before the replay; reported only)

Owner request, 24 Dec 2026: « continue avec le diagnostic GWAYA quantique et le juge à 1024 tokens si disponible ».

**Status of everything in this section: reported only.** Both diagnostics are post hoc and use the 80 requests the three runs have already seen. **No verdict, threshold or rule changes.** The three receipts keep their decisions (quantum run 1 FAIL, bio PASS, quantum run 2 PASS). A rule that used the judge on AUDITED candidates, or a serving cap above 512 tokens, would need a **new pre-registration and fresh requests**.

### D1. Why GWAYA rejected a request (CPU, from the sealed receipts; already computed)

A request is *GWAYA-rejected* when its first accepted candidate is not VERIFIED, or when it has no accepted candidate. Each rejected request falls in exactly one class:

* **G0**: no draw passed the visible assert (the GWAYA row is not `accepted`; there is no candidate).
* **G1**: a draw passed the visible assert, judge A did not return VERIFIED (it returned AUDITED), and that first candidate **passes all hidden asserts**.
* **G2**: the same, but the first candidate **fails a hidden assert**.

| run | receipt (sha256 of the seal) | GWAYA-rejected | G0 | G1 (correct, only AUDITED) | G2 (wrong, AUDITED) |
|---|---|---|---|---|---|
| quantum run 1 (`num_predict` 512) | `e23b0bce…` | 25 | 13 | 7 | 5 |
| quantum run 2 | `580978ca…` | 23 | 2 | 13 | 8 |
| bio | `84a61b8b…` | 11 | 0 | 10 | 1 |

In bio and in quantum run 2, every judge veto (3 + 3) was the 512-token serving cap (`judge_refusals`), not a score.
Most rejected requests of run 2 and bio therefore had a correct first candidate that judge A could not confirm by agreement. D1 does not say why agreement failed; the AUDITED reasons are in the receipts.

### D2. Judge replay with the cap at the scorer's 1024 tokens (one GPU run, `scripts/junior_judge_replay.py`)

**Question.** On the candidates of the three runs, does the DPO v4 judge's score separate hidden-correct from hidden-wrong first candidates, including the AUDITED ones it never saw and the ones over 512 tokens it refused?

**Candidate set (fixed by the receipts).** For each receipt, every request whose GWAYA row is `accepted`: its `code`, the first visible-passing candidate. 27 (quantum run 1), 38 (quantum run 2) and 40 (bio) candidates, 105 in all. Each keeps its GWAYA status and reason, its hidden verdict, and how the run handled it (junior / judge_veto / gwaya_rejected). The script stops if a receipt's file sha256 or seal, the request-set sha256 or a count differs. 25 candidates of run 1 and run 2 are the same text: they are scored twice, which checks that the score is reproducible.

**Scoring.** The judge of the request's domain (the adapters of measurement run `20261223T161119`, files re-hashed), the judge prompt the runner used (`judge_prompt`), and **no serving cap** (`serve_cap=False`). Anything up to the scorer's 1024 tokens is scored; a longer candidate is refused and counts as not kept; nothing is truncated. Before any candidate, one synthetic probe of 960–1024 tokens per adapter is scored, and free VRAM is recorded before and after the load, during the probes and during scoring. The T4 measurement's "1024" probe had 1,112 tokens and was refused, so VRAM near 1,000 tokens has never been measured.

**Limit, stated before the run.** No inner-validation item is longer than 512 tokens (quantum: 126 items, at most 474 tokens; bio: 88 items, at most 254). The thresholds were fitted on those items only. **A score of a candidate over 512 tokens is an extrapolation in length**, and so is any comparison of such a score with a threshold.

**Three analyses** (pure function of the sealed receipt, `--analyze`; `wrong` = fails the hidden verdict, the original false-accept definition; the CORRECTABLE class of Amendment 4 is not computed for candidates the runs did not hand out):

* **(a) Too-long candidates** (512 < tokens ≤ 1024) of bio and of quantum run 2: score, the threshold the run used (bio p070 −5.620, quantum p080 −3.058), kept or vetoed on score, hidden verdict. The same list is printed for quantum run 1 (p060 −5.256).
* **(b) Per run, among AUDITED candidates and separately among VERIFIED ones:** number correct and wrong; AUROC of the judge score, hidden-correct against hidden-wrong, exact, flagged "too few" when a class has fewer than 5 scored items; and for each calibrated threshold of the domain (quantum p060 −5.256, p070 −4.153, p080 −3.058; bio p060 −6.748, p070 −5.620; bio p080 is UNCALIBRATED) the number of correct and of wrong candidates kept.
* **(c) What-if table per run,** next to the run's real figures (junior answers, correct, wrong, wrong rate with its Wilson 95 % interval), at the run's own threshold and serve cap 1024:
  * `cap1024_verified_only`: VERIFIED and judge score ≥ threshold. This is the run's rule with only the cap raised.
  * `cap1024_judge_on_verified_and_audited`: VERIFIED or AUDITED, and judge score ≥ threshold.
  * `verified_alone_or_audited_judged`: VERIFIED without the judge, or AUDITED and judge score ≥ threshold.

  The same three rows are also printed for the domain's other thresholds, marked as not the run's.

Also reported: whether the replay reproduces what each run did (every junior answer scored at or above the run's threshold with at most 512 tokens; the six length refusals with the same token counts), and the largest score difference between the 25 duplicated candidates.

**Reading rules, fixed now.** These are small samples: 12, 21 and 11 AUDITED candidates, with 5, 8 and 1 wrong ones. An AUROC with a class under 5 items is not interpreted. Run 1 and run 2 share requests and 25 candidates, so they are not independent. The candidates are stdlib Python and the judges were trained on library-style code (§3). Nothing here can show that a new rule is safe; at most it says whether one is worth pre-registering.

**GPU conduct.** Both T4 leases, as the first-test runner takes them. The run never starts (exit 75, nothing written) if a lease is held by someone else, if an Ollama model it did not load is resident (never evicted), if free VRAM is under 9,000 MiB of need plus the 4,300 MiB floor, or if under 10 GB of RAM is available. Free VRAM is polled four times a second; a reading under the floor kills the judge process at once and the receipt is sealed ABORTED. Two extra guards stop earlier: 3,000 MiB of headroom above the floor before the first probe, 1,000 MiB before each candidate. Every score is appended to a checkpoint, so an interrupted run (hard stop, lease lost) resumes without rescoring. The judge is unloaded and the leases released in a `finally`. Hard stop: start + 45 min. Expected GPU time: about 10 to 12 minutes, of which about 7 are the load.

**Serving option, not used by any run so far.** `scripts/junior_companion_first_test.py --judge-serve-cap N` (512 to 1024, default 512, recorded in the receipt) lets a later, separately pre-registered run serve candidates over 512 tokens. The default and every rule are unchanged.
