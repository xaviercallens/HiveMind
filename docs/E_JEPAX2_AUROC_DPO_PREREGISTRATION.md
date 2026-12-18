# JEPA-X² AUROC-oriented preference training (Rust / Bio / Quantum): pre-registration, 18 Dec 2026 06:50 Paris

Written **before** any training. Agora Hermes wave 3 (#1178), after the honest R0 baselines (#1180) showed that no warm-start adapter separates oracle-verified code from oracle-rejected near-misses better than its base model (paired Δ: Rust −0.020, Bio +0.056, Quantum −0.003, all inside their CIs).

## Method (`scripts/train_jepa_x2_auroc_dpo.py`)

- **Pairs:** (oracle-verified candidate, oracle-rejected near-miss) of the **same train task**, at most 10 per task, built from the train tasks only.
- **Loss:** DPO (β 0.1) with the **start checkpoint as frozen reference** (log-probs precomputed once) plus Run 7's chosen-NLL anchor. LoRA on the same 18 `ker(V₀)` modules, projected after every step. lr 2e-5, 60 optimizer steps (2 pairs × 2 accumulation), seed 20261218.
- **Selection:** AUROC of the mean token log-probability on the **validation** tasks, evaluated every 15 steps. A state is kept only if it beats the best so far by more than 0.005. The test tasks are never scored during training.
- **Zero-forget gate:** ‖BAV₀ᵀ‖ < 1e-5 and WikiText / LAMBADA NLL drift ≤ +0.005, checked on the selected state.
- **Test, scored once:** the 8 historical test tasks of R0 (task-cluster bootstrap, 10,000 resamples) for base, start and trained, with paired deltas; plus the 12 new B2 test tasks, **report-only**.

## Data (candidate caches, labelled by the real oracles, sha256 in `E_JEPAX2_AUROC_DPO_CACHE_SUMMARY_2026-12-18.json`)

| Domain | Train tasks / pairs source | Validation | Test (historical) | Extended |
|---|---|---|---|---|
| Rust/Verus | 8 original train tasks (64 candidates: 27 pass / 37 fail) | 12 B2 tasks (81: 28/53) | 8 (63: 30/33, = R0) | 12 B2 (84: 25/59) |
| Quantum | 14 tasks (96: 45/51) | 12 B2 (60: 33/27) | 8 (50: 23/27, = R0) | 12 B2 (80: 45/35) |
| Bio | 22 tasks: 8 original + 12 B2 + 2 (152: 78/74) | 12 B2 validation (100: 45/55) | 8 (48: 24/24, = R0) | 12 B2 test_ext (99: 51/48) |

Validation, test and extended candidates are deduplicated (char 5-gram Jaccard < 0.85) against the train references of their domain.

## Gate and outcomes (fixed now)

- **PROMOTE:** a state was selected on validation, the zero-forget gate holds, **and** the paired Δ(trained − start) on the 8 historical tasks has its 95 % CI lower bound above 0.
- **TREND (not promoted):** a state was selected, the point Δ ≥ +0.03, but the CI includes 0.
- **HOLD:** no validation gain, a zero-forget breach, or Δ < +0.03.
- Dispatch Wave 2 targets, reported as they are: Rust ≥ 0.78, Bio ≥ 0.78, Quantum ≥ 0.65 (the base model already exceeds the Quantum figure, so it cannot be credited to the adapter).
- **Budget:** at most 60 GPU-minutes per domain, one run, no repeat with other seeds. "Not met" is a plausible outcome and will be reported as such.

## Known limits, stated before the run

- **8 task clusters** at test: CIs are wide, and PROMOTE is hard to reach even for a real gain of a few points.
- **Rust has only 8 train tasks**, so its pairs overfit easily; validation selection is the guard.
- **Bio v2 was selected on the 8 historical tasks**, so its start score is optimistic.
- **Quantum test is one positive short** of the 24-per-class minimum (one task is removed by deduplication).
- The selection metric (mean token log-probability) is also the test metric, so a gain measures preference for verified code, not that the model writes more verified code. Pass-rate is evaluated by the existing 5-seed re-score, not here.

## Result (18 Dec 2026, 06:39–08:05 Paris, T4, as registered): **PROMOTE on preference AUROC in all three domains**

Smoke (Rust, 2 steps) passed, then the full run (Bio, Rust, Quantum; 60 steps each, 3,768 s in total). All three selected the **last** validation checkpoint (step 60); the zero-forget gate held (‖BAV₀ᵀ‖ ≈ 2–4e-7; WikiText/LAMBADA drift +0.0003 to +0.0010).

AUROC of mean token log-probability, oracle-verified vs oracle-rejected, task-cluster bootstrap (10,000 resamples), 95 % CI:

| Domain | Split (tasks) | Base | Start | **Trained** | Δ trained − start |
|---|---|---|---|---|---|
| Bio | Historical test (8) | 0.620 | 0.663 | **0.790** [0.643, 0.962] | **+0.127** [+0.025, +0.211] |
| Bio | New test_ext (12), report-only | 0.571 | 0.556 | 0.614 [0.538, 0.720] | +0.058 [+0.038, +0.127] |
| Rust/Verus | Historical test (8) | 0.788 | 0.751 | **0.917** [0.791, 1.000] | **+0.167** [+0.021, +0.371] |
| Rust/Verus | New test (12), report-only | 0.748 | 0.784 | 0.859 [0.752, 0.955] | +0.075 [+0.005, +0.135] |
| Quantum | Historical test (8; 23/27, below the N rule) | 0.738 | 0.738 | **0.870** [0.758, 1.000] | **+0.132** [+0.082, +0.210] |
| Quantum | New test (12), report-only | 0.596 | 0.592 | 0.637 [0.546, 0.766] | +0.045 [+0.014, +0.098] |

Registered outcomes: **PROMOTE** for each domain (a state was selected on validation, the zero-forget gate holds, and the paired Δ vs start has CI_lo > 0 on the 8 historical tasks). Dispatch Wave 2 AUROC targets (Rust ≥ 0.78, Bio ≥ 0.78, Quantum ≥ 0.65): point estimates **met** (0.917, 0.790, 0.870); the lower CI bounds of Bio (0.643) and Quantum (0.758) are below their targets for Bio only.

Reading, with the caveats that matter:
- **The gain is real but smaller on tasks nobody has touched before.** On the 12 new tasks the improvements are +0.045 to +0.075 (CIs still above 0), against +0.13 to +0.17 on the 8 historical tasks, which earlier checkpoints were selected on. The fresh-task numbers are the more reliable estimate of what generalises.
- **Still climbing:** validation AUROC rose at every evaluation and the best state was the last (Bio 0.636 → 0.729, Rust 0.696 → 0.789, Quantum 0.580 → 0.647). 60 steps is not the plateau. By the registered rule there is no second run; a longer schedule needs a new amendment.
- **Rust is trained on only 8 tasks (70 pairs).** Its gain over the *base* model has CI_lo 0.0 on the historical set, and the result should be read as promising, not settled.
- **This measures preference, not generation.** A model can rank verified code higher without writing more of it. The pass-rate check below is therefore a precondition for any claim about the checkpoints.
- Checkpoints (local, private, not published): `hivemind_lean4_jepa/x2_auroc_dpo/jepa_{bio,rust_verus,quantum}_auroc_dpo_7b_p0.pt`.

## Addendum, pass-rate check (written 18 Dec 12:40, before it runs)

Bio and Quantum: `scripts/rescore_jepa_x_bio_quantum.py`, seeds 1–5, the 8 historical tests, each trained checkpoint once. Gate for "no generation regression": the model-dependent part of the composite (`40·T1 + 30·T2 + 15·SymR@5`) of the trained checkpoint is **at least the start checkpoint's minus 2.0 points**. Start references: Bio v2 = 70.48 (85.73 and 85.48 composites, local part 15); Quantum v1 = 36.41. Rust has no pass-rate re-score tool in the repository; it is **not checked** and stays flagged. A pass is not a promotion for deployment, which stays with the owner.

## Pass-rate check result (18 Dec, 11:29–14:50 UTC, T4): **FAILED for Bio and Quantum, the DPO checkpoints are NOT usable**

5-seed re-score of the 8 historical tests with each trained checkpoint (the gate registered in the addendum above: model-dependent part ≥ start − 2.0).

| Domain | Start (model-dependent part of the composite) | Trained, seeds 1–5 | Mean | Gate |
|---|---|---|---|---|
| Bio | 70.48 | 71.09, 57.34, 53.59, 53.59, 57.34 | **58.59** | **fail (−11.9)** |
| Quantum | 36.41 | 24.92, 28.67, 21.17, 47.42, 16.17 | **27.67** | **fail (−8.7)** |

Reading: ranking verified code above near-misses (AUROC +0.13 on the historical tests) came with **worse generation**: the pass rate fell, in Quantum turn-1 from about 0.4 to 0.125 on four seeds. Preference AUROC and task pass-rate are different objectives, and optimising the first with a weak likelihood anchor (0.1) and lr 2e-5 traded away the second. **The PROMOTE verdicts above stand only as statements about the ranking metric; none of these checkpoints may be used.** Rust has no pass-rate re-score tool and is unchecked, so its PROMOTE carries no more weight. Receipts: `E_JEPAX2_AUROC_DPO_PASSRATE_{BIO,QUANTUM}_2026-12-18.json`.

## Length audit of the candidate sets (18 Dec, CPU, before the next runs)

AUROC of code length alone (verified vs rejected): Rust val 0.57 / test **0.68** / ext 0.42; Bio val 0.47 / test 0.59 / ext 0.56; Quantum val 0.63 / test **0.63** / ext 0.58 (characters; lines similar). Several sets carry a length signal larger than the ±0.08 tolerance that the Agora line enforces. The pooled AUROCs above can therefore partly reflect length. From now on every receipt also reports the **within-task** and **length-matched (≤ 15 %)** pairwise AUROC, and the per-candidate scores.

## What the Agora line (Antigravity, Alice & Bob machine) is, measured on 18 Dec

- **Data:** the most advanced part. 9 sealed shards, 124 triples (86 Python, 38 Lean 4), waves 3–17 including the Alice & Bob SDK examples (wave 10), the cat-qubit end-to-end tasks (wave 13), the elevator/burst and cat-FT tasks (wave 15), plus 80 held-out-style tasks in our task schema (`amendment_q1`: 32 train / 16 val / 16 test_ext; `ood_w5`: 8 val / 8 test_ext), with length-deconfounded audits.
- **Model side:** a 64-dimension ker(V₀) head (16 MiB of GPU). Its T4 campaign of 18 Dec (11:35–11:45 UTC) was **rejected by its own 5-gate ratchet** (gate 4: RankMe 32.65 < 85); blind held-out AUROC 0.715 against 0.719 for the incumbent, n = 32 (16/16).
- **Not re-verifiable here:** the Alice & Bob provider (`qiskit_alice_bob_provider`) is not installed on this VM, so their provider-based triples carry the other machine's oracle label.

## Run "quantum_combo": our recipe on their data, with a generation-safe anchor (written 18 Dec ~16:30 Paris, before the run)

- **Train:** our 14 train tasks + Agora's 32 `amendment_q1` train tasks = **46 tasks, 307 oracle-labelled candidates**, plus **54 Python shard pairs** (their oracle label, the provider-based ones not re-verifiable here). Agora tasks are kept only if their reference passes and their wrong code fails **our** oracle (2 dropped) and they are < 0.85 similar to our val/test/ext references (0 dropped).
- **Selection (validation only):** our 12 B2 val tasks + Agora's 23 kept val tasks = **35 tasks, 220 candidates**.
- **Test, scored once:** our 8 historical tasks (50 candidates, 23/27, as before) and our 12 B2 ext tasks (80); **Agora's blind test_ext + ood_w5: 23 tasks, 173 candidates, report-only**, never used for training or selection.
- **Recipe change vs the failed v1:** chosen-NLL anchor **1.0** (v1: 0.1), lr **1e-5** (v1: 2e-5), 120 steps, evaluations every 30 steps, β 0.1, seed 20261218. Start checkpoint `jepa_quantumlm_7b_nf4_p0.pt`; the Quantum-only DPO v1 checkpoint is scored on the same sets (`--compare-checkpoint`) for a paired comparison.
- **Gate (all must hold to call it usable):**
  1. a state selected on validation, zero-forget gate held;
  2. paired Δ(trained − start) on the 8 historical tests with CI lower bound > 0, **and** the within-task and length-matched AUROC of the trained model above the start's;
  3. **5-seed pass-rate re-score: the model-dependent part ≥ 36.41 − 2.0 = 34.41.**
  Failing (3) means "not usable", whatever the AUROC.
- **Better than Quantum-only?** reported as paired Δ(trained − Quantum-only v1) on the 12 ext and 23 Agora blind tasks; "combination helps" only if the point estimate is positive on both and the CI lower bound is > 0 on at least one.
- **Budget:** one training run ≤ 60 GPU-minutes + one 5-seed re-score; no repeat with other seeds. Not met is a plausible outcome.

## Eval-only length-controlled re-score of the three v1 checkpoints (same date, same GPU window)

No training. Each saved checkpoint is scored again on val/test/ext with per-candidate scores dumped, and the within-task and length-matched AUROC computed for base, start and trained. "AUROC gain confirmed" only if the trained model's within-task AUROC exceeds the start's by ≥ 0.03 on the historical test **and** on the extended test. This changes no earlier verdict (the Bio and Quantum checkpoints already fail the pass-rate gate); it tells how much of the AUROC gain was real ranking and how much length.

## Result of "quantum_combo" (18 Dec 2026, 17:02–19:19 Paris, T4, as registered): **passes the registered gate, narrowly; the combination does not beat Quantum-only on ranking**

Run as registered (commit `737facd2`): 120 steps, chosen-NLL anchor 1.0, lr 1e-5, 470 training pairs (307 oracle-labelled from 46 tasks + 54 Agora shard pairs + pairs from the rest), selection on 35 validation tasks, final state selected (validation AUROC 0.590 → 0.630 → 0.649 at steps 0/90/120, rising at every evaluation). ‖BAV₀ᵀ‖ 1.9e-7, WikiText / LAMBADA drift +0.0001.

**Ranking (AUROC of mean token log-probability, task-cluster bootstrap, 95 % CI):**

| Test set | Start | Combination | Δ vs start | Quantum-only v1 | Combination − Quantum-only |
|---|---|---|---|---|---|
| 8 historical tasks | 0.738 | **0.841** [0.711, 0.983] | **+0.103** [+0.038, +0.188] | 0.870 | −0.029 [−0.075, +0.004] |
| 12 B2 test tasks | 0.592 | 0.606 | +0.015 [−0.014, +0.048] | 0.637 | **−0.031** [−0.075, −0.006] |
| 23 Agora blind tasks (never trained on) | 0.632 | **0.699** [0.620, 0.799] | **+0.066** [+0.025, +0.120] | 0.701 | −0.002 [−0.047, +0.043] |

**Length control** (same-task pairs, and pairs whose lengths differ by ≤ 15 %): the gain is not a length artefact. Historical: within-task 0.793 → 0.963, length-matched 0.712 → 0.949; Agora blind: 0.730 → 0.846 and 0.663 → 0.808; 12 B2 tasks: 0.722 → 0.762 and 0.708 → 0.761 (small, as in the pooled figure).

**Generation (the decisive gate; 5 seeds on the 8 historical tests, model-dependent part of the composite):**

| | Start | Combination, seeds 1–5 | Mean | Gate (≥ start − 2.0 = 34.41) |
|---|---|---|---|---|
| Quantum | 36.41 | 38.67, 29.92, 37.42, 29.92, 38.67 | **34.92** | **pass, by 0.51** |

For comparison the Quantum-only v1 (anchor 0.1, lr 2e-5) scored 27.67 and failed the same gate. The composite on the published scale is 49.92, of which 15 points are the constant local-check score; with the real local checks (0.0, no real quantum project tests pass here) the corrected composite is 34.9, below the Christmas target of 45.

Gate outcome: (1) state selected, zero-forget held — yes; (2) Δ vs start CI_lo > 0 on the historical tests, and within-task and length-matched AUROC above the start's — yes; (3) generation ≥ 34.41 — yes, narrowly. **Registered verdict: usable, with a thin margin on (3).** It is not a generation improvement (−1.5 against the start, inside the seed-to-seed spread of about ±5), so the claim is limited to "ranking improved without measurable loss of generation".

**Does combining with Agora's data help?** No, at the ranking level: Δ(combination − Quantum-only) is ≤ 0 on all three sets, significantly negative on the 12 B2 tasks. Data and recipe changed together (anchor 1.0, lr 1e-5 vs 0.1, 2e-5), so the design cannot say whether the extra data hurt ranking or the gentler recipe did; what it shows is that the gentler recipe preserves generation and costs about 0.03 AUROC.

Agora's own result for context: its 64-dimension head was rejected by its ratchet (RankMe 32.65 < 85; blind AUROC 0.715 vs 0.719).

Caveats: 8 task clusters at the historical test; Alice & Bob provider pairs (shards) carry the other machine's oracle label; one training run, one seed, as registered; the combination checkpoint is local and private (`hivemind_lean4_jepa/x2_quantum_combo/`), not published.

Receipts: `E_JEPAX2_QUANTUM_COMBO_RESULTS_2026-12-18.json` (with per-candidate scores), `E_JEPAX2_QUANTUM_COMBO_PASSRATE_2026-12-18.json`.

## Result of the eval-only length audit of the three v1 checkpoints (18 Dec 2026, 19:20–19:49 Paris, T4): **AUROC gains confirmed for all three; generation verdicts unchanged**

No training. Each saved checkpoint was scored again on the validation, historical-test and extended-test candidates (per-candidate scores in the receipt), as registered. Pairwise AUROC inside each task ("within-task") and among pairs whose lengths differ by ≤ 15 % ("length-matched"); start → trained.

| Domain | Set | Length alone | Within-task | Length-matched | Pooled (start → trained) |
|---|---|---|---|---|---|
| Rust | historical test (8) | **0.682** | 0.624 → **0.915** | 0.685 → **0.815** | 0.751 → 0.917 |
| Rust | extended (12) | 0.418 | 0.880 → 0.930 | 0.939 → 0.985 | 0.784 → 0.859 |
| Bio | historical test (8) | 0.592 | 0.792 → 0.831 | 0.698 → 0.755 | 0.663 → 0.790 |
| Bio | extended (12) | 0.558 | 0.564 → **0.817** | 0.585 → **0.813** | 0.556 → 0.614 |
| Quantum | historical test (8) | 0.628 | 0.793 → **0.988** | 0.712 → **0.983** | 0.738 → 0.870 |
| Quantum | extended (12) | 0.583 | 0.722 → 0.810 | 0.708 → 0.805 | 0.592 → 0.637 |

Registered rule ("AUROC gain confirmed" if the trained model's within-task AUROC exceeds the start's by ≥ 0.03 on **both** the historical and the extended test): **met in all three domains.** The Rust historical test has a strong length signal (0.682), which inflated its pooled figure; the length-matched gain (+0.13) is the honest size there.

Unchanged by this audit: the Bio and Quantum v1 checkpoints **fail the generation gate** (model-dependent part 58.6 and 27.7 against 70.5 and 36.4) and are not usable; Rust has no pass-rate tool. The audit says the ranking improvement was real, not that the models got better at writing code.

Receipt: `E_JEPAX2_AUROC_DPO_LENGTH_AUDIT_2026-12-18.json` (per-candidate scores included).

## Operational note, 18 Dec 21:40 Paris

After this queue ended and HiveMind was restored, the AgoraSwarmHermes session started a night job (`run_verified_selftrain.py`, Qwen3-4B, 8.8 GB) on the same T4. With the restored bee expert (4.8 GB) that leaves 1.2 GB free, under the 4,300 MiB headroom rule of AGENTS.md. It was not touched (not ours); the other session was asked to coordinate through the GPU lease.
