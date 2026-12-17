# E-JEPAX-BQ: audit and seeded re-score of JEPA-X BioLM and QuantumLM (pre-registration)

**Owner request, 13 Dec 2026.**
- LeanLM v3, SecLM and PhysLM are accepted as they are.
- Complete and stabilise **BioLM at 94–95 %** and **QuantumLM at 51–52 %** (composite score).
- Audit and align the work, using the T4.

This document is written and pushed **before any re-score is run**.

## Known when written

The v2 loop receipt (`artifacts/experiments/JEPA_X_V2_AUTONOMOUS_LOOP_RECEIPT.json`, 5 Dec 2026, 7B scale) gives:

| Domain | Best composite | Turn-1 | Turn-2 | Sym R@5 | Where the best came from |
|---|---|---|---|---|---|
| BioLM | 94.84 | 8/8 | 8/8 | 0.656 | warm-start checkpoint, iteration 0 (trained iterations scored 70.8 and 82.6) |
| QuantumLM | 51.41 | 1/8 | 5/8 | 0.844 | warm-start v1 checkpoint (`jepa_quantum_v2_7b_p0.pt` does not exist; both trained iterations scored about 31) |

Composite = 40·T1 + 30·T2 + 15·SymR@5 + 15·local-project pass rate, scored on **8 held-out tasks per domain**. One task moves T1 by 5 points.

## Audit findings (CPU only, before any GPU run)

1. **`local_project_pass_rate` is hard-coded to 1.0** (`local_ok = 1.0` in `jepa_x_v2_autonomous_improvement_loop.py`). Those 15 points never depended on a test result.
2. **No direct leakage.**
   - DPO/RFT data come only from `split == "train"` tasks.
   - No mined bio pair names or copies a test function.
3. **Train and test tasks are templated near-duplicates**, measured as reference-code similarity with difflib on normalised code:
   - Bio:
     - `isoelectric_point` ↔ `protein_mw`: 0.925
     - `gravy_hydropathy` ↔ `protein_mw`: 0.913
     - `gudhi_betti1_loop` ↔ `gudhi_betti0`: 0.958
   - Quantum:
     - `bell_psi_minus` ↔ `phi_minus_state`: 0.958

   The held-out set therefore measures near transfer, not generalisation.
4. **The quantum mined corpus has `parametric_quantum:rx_decomp_*` pairs** at 0.81 similarity to the test task `q_test_rx_from_h_rz_h`. That task stayed unsolved, so it did not inflate the score, but it must be removed before any training.

## What is run

The current checkpoints are re-scored as they are, **with no training**:
- BioLM: `jepa_bio_v2_7b_p0.pt`.
- QuantumLM: `jepa_quantumlm_7b_nf4_p0.pt`, the file the loop falls back to.

The setup is the loop's own:
- Qwen2.5-Coder-7B in 4-bit;
- ker(V_0) calibration on WikiText-2 plus LAMBADA;
- the same 8 test tasks, 8 samples and 4 repair samples;
- the same latent-retrieval evaluation.

There are **5 sampling seeds** (1, 2, 3, 4, 5). `torch.manual_seed(s)` is set before each two-turn evaluation.

Each seed reports:
- T1 and T2;
- Sym R@5 (computed once: it does not sample);
- the **published composite**, with local projects at 1.0;
- the **corrected composite**, with the actual pass rate of `spec['local_checks']`;
- the **model-dependent part**, 40·T1 + 30·T2 + 15·SymR@5, out of 85.

The run uses the T4 under the usual guards: at least 4,300 MiB free; the loop's polite-wait on other GPU work; no Hugging Face push.

## Reading rule (fixed now)

- **Met and stable.** The mean over the 5 seeds of the published composite is ≥ 94.0 for BioLM or ≥ 51.0 for QuantumLM.
  - Results are reported with their range.
  - The corrected composite and the model-dependent part are reported next to it.
- **Not met.** A mean below those values.
  - Only then is training attempted, under a separate amendment written before it runs.
  - That amendment comes after removing the near-duplicate leakage and the `rx_decomp` pairs, and it must name its data: Oncology-Epigenetics v2.4.0, Genetic and QuantumComputing repos, Qiskit/Stim/QuTiP tutorials.
- **Never claimed:** crossing 95.0 by hill-climbing on these 8 held-out tasks. With 8 tasks, a gain of a point or two is noise.

## Not changed

LeanLM v3, SecLM v2 and PhysLM v2: no re-score and no training.

## Results (13 Dec 2026, 18:18–20:14 Paris, T4, no training)

Receipts:
- `artifacts/experiments/E_JEPAX_BQ_RESCORE_BIO_2026-12-13.json`;
- `artifacts/experiments/E_JEPAX_BQ_RESCORE_QUANTUM_2026-12-13.json`;
- the leakage audit, `E_JEPAX_BQ_LEAKAGE_AUDIT_2026-12-13.json`.

### BioLM (`jepa_bio_v2_7b_p0.pt`): **NOT MET**

Sym R@5 = 0.6484. Local checks: real pytest on SocrateAI-Scientific-Genetic, 22 tests passed, so the 1.0 is
genuine.

| seed | T1 | T2 | published composite | model-dependent (/85) |
|---|---|---|---|---|
| 1 | 6/8 | 7/8 | 80.98 | 65.98 |
| 2 | 6/8 | 8/8 | 84.73 | 69.73 |
| 3 | 7/8 | 7/8 | 85.98 | 70.98 |
| 4 | 8/8 | 8/8 | 94.73 | 79.73 |
| 5 | 6/8 | 7/8 | 80.98 | 65.98 |

- Mean **85.48**, range [80.98, 94.73], against the rule's ≥ 94.0.
- The published 94.84 is the best draw. Seed 4 reproduces it at 8/8; the other seeds get 6–7/8 at Turn-1.
- The test tasks that usually fail are `isoelectric_point` and `longest_orf`, the two the v2 publication said were "closed".
- Model-dependent part: mean 70.48 out of 85.

### QuantumLM (`jepa_quantumlm_7b_nf4_p0.pt`): **MET AND STABLE**, with a caveat

Sym R@5 = 0.8438.

| seed | T1 | T2 | published composite | model-dependent (/85) |
|---|---|---|---|---|
| 1 | 2/8 | 4/8 | 52.66 | 37.66 |
| 2 | 3/8 | 4/8 | 57.66 | 42.66 |
| 3 | 2/8 | 3/8 | 48.91 | 33.91 |
| 4 | 2/8 | 2/8 | 45.16 | 30.16 |
| 5 | 2/8 | 4/8 | 52.66 | 37.66 |

- Mean **51.41**, exactly the published 51.41, range [45.16, 57.66], against the rule's ≥ 51.0.
- Model-dependent part: mean 36.41 out of 85.
- **Caveat: QuantumLM's "local checks" run no test.** `spec['local_checks']` only records that repositories and files
  exist: `quantum_computing_repo_present`, `triangular_lean_files: 9` and `rusty_sundials_qf_pgpe_present`. The 15
  points these checks contribute are therefore not a verification. Without them the mean is 36.41.
- `rx_from_h_rz_h` was solved on 2 seeds. That task is close to the `rx_decomp` pairs in the mined corpus (audit
  finding 4), so it may be contaminated.

### Audit, summarised

1. `local_project_pass_rate` is hard-coded to 1.0. It is a real test for BioLM and a file-presence check for QuantumLM.
2. The loop's ratchet chooses checkpoints **on the 8 test tasks**, which is test-set selection. Combined with sampling
   noise at 8 tasks (one task is worth 5 points at T1), this explains a published best draw.
3. Train and test tasks are templated near-duplicates in both domains.
4. There is no direct leakage of test tasks into DPO/RFT data.

Next: BioLM needs training to reach 94–95 %, under a separate amendment written before it runs, as this document requires.

## Amendment B1: BioLM training to a 5-seed mean ≥ 89 (13 Dec 2026, written before any training or task building)

**Owner, 13 Dec, after the re-score:** "start the BioLM and target 89 %, it will be enough". The gate drops from 94 to
**89** by the owner's decision. QuantumLM is not trained: it met its rule.

**Start:** `jepa_bio_v2_7b_p0.pt`. Its re-score is mean 85.48, range 80.98–94.73.

### New tasks: selection rule, fixed before opening the repositories

1. **Sources:** `SocrateAI-Scientific-Oncology-Epigenetics` at tag **v2.4.0** and `SocrateAI-Scientific-Genetic-pr` at
   its current `HEAD`, whose sha is recorded in the receipt. They are read only, as data; none of their experiments are
   run.
2. **Eligibility:** a top-level Python function is eligible when all of these hold:
   1. it is pure: it uses only the standard library, `math` or `numpy`; it does no file, network or GPU I/O; any
      randomness it uses is seeded;
   2. its body has 60 lines or fewer;
   3. at least one existing `pytest` test in the same repository calls it.
3. **Task:** each eligible function becomes one task. The prompt gives its signature and a one-paragraph description.
   The reference is the function, the wrong code is a trivial stub, and the harness holds the `assert` checks taken
   from or derived from its repo tests. A task whose reference fails its own harness is dropped.
4. **Deduplication:** a task is dropped if its prompt **or** its reference code reaches a difflib similarity of
   **≥ 0.85** to any of the 8 historical test tasks.
5. **Order and cap:** tasks are taken in sorted `path::function` order, up to **48**.
6. **Split** by `int(sha256(task_id), 16) % 4`:
   - 0 gives **validation**;
   - 1 gives the **extended test**, frozen and report-only;
   - 2 and 3 give **train**.

   The task list and its sha256 are committed before training starts.

No task is chosen or edited because it resembles a failing historical test (`isoelectric_point`, `longest_orf`).

### Training: changes to the loop, in code

- A new driver `scripts/train_jepa_x_biolm_b1.py` reuses the loop's own pieces: backbone, ker(V_0) LoRA, compiler
  mining, DPO/RFT step, latent stage.
- **Selection** is made on the validation tasks only. The 8 historical test tasks are **never** evaluated during training.
- Training data: the historical train tasks plus the new train tasks, through the loop's compiler mining.
- The zero-forget check is unchanged: WikiText and LAMBADA NLL against the base.
- No Hugging Face push. The loop receipt on Disk 2 is backed up first.
- **Budget:** at most 4 iterations and **2.5 GPU-hours** of training, under the T4 guards (≥ 4,300 MiB free) with the
  polite-wait. When the budget runs out, the run stops and reports as it stands.

### Gate (fixed now)

- The best-on-validation checkpoint is scored **once** by `rescore_jepa_x_bio_quantum.py` on the 8 historical test
  tasks, with seeds 1–5.
- **Met:** the mean published composite is **≥ 89.0**. The local check is the real pytest result.
- The extended test, the validation score, the model-dependent part and the range are reported beside it, never instead
  of it.
- **Not met:** the run reports "not met" and stops. No extra iterations, and no re-run with other seeds.
- **Expectation, stated in advance:** a mean of 89 needs about 7.2/8 at Turn-1 on average, against about 6.4/8 today.
  "Not met" is a plausible outcome.

## Amendment B1, result (14 Dec 2026, 00:12 Paris): **NOT MET**

Run as registered. Training started at commit `8ada4708` and stopped after 4 iterations (`max_iters`, 9,412 GPU-seconds), with iteration 3 selected on validation. The single scoring then ran on the 8 historical test tasks with 5 seeds.

| | Validation (3 tasks) | Extended test (2 tasks, report only) | **Historical test (8 tasks, 5 seeds)** |
|---|---|---|---|
| Start checkpoint | 48.06 | not scored | 85.48 (seeds 80.98–94.73) |
| B1, iteration 3 | 95.66 | **0/2 on all 5 seeds** | **78.30** (73.05–85.55) |

- Gate: mean ≥ 89.0, so **not met**. B1 also scores below its start checkpoint (78.30 against 85.48).
- Diagnosis: selection on 3 validation tasks overfitted. Validation rose from 48 to 96 while both extended-test tasks stayed unsolved and the historical test fell.
- Sym R@5 rose from 0.648 to 0.703 and no forgetting was detected (WikiText Δ 0.0009, LAMBADA Δ 0.0006). The retrieval side improved; the code-generation side regressed.
- Per this amendment, no further run is made under B1. `jepa_bio_b1_7b_p0.pt` (sha256 `f43ac16f…3a57ff`) is not promoted, and the published BioLM checkpoint stays `jepa_bio_v2_7b_p0.pt` (5-seed mean 85.48).
- Receipts: `artifacts/experiments/E_JEPAX_BQ_B1_TRAINING_2026-12-13.json`, `E_JEPAX_BQ_B1_RESCORE_BIO_2026-12-13.json`.
- A future attempt needs a new amendment, with a validation set large enough to select on (at least 12 tasks).

## Amendment B2 (Pre-Registered Before Any GPU Run): BioLM Validation-Hardened Training (>= 12 Validation Tasks)

**Written and committed before any B2 task extraction or GPU training runs.**

- **Start checkpoint:** `jepa_bio_v2_7b_p0.pt` (5-seed mean `85.48`, range `[80.98, 94.73]`).
- **Root cause addressed from B1:** B1 selected checkpoints on only `3` validation tasks, overfitting validation (`48.06 -> 95.66`) while regressing on historical test (`85.48 -> 78.30`) and scoring `0/2` on extended test.
- **Validation-set minimum gate (hard pre-flight refusal):** B2 refuses to start training unless `len(val_tasks) >= 12` AND `len(extended_test_tasks) >= 8`, extracted strictly from pure Python/BioPython/GUDHI/NumPy unit-tested functions in public repositories (`SocrateAI-Scientific-Oncology-Epigenetics` v2.4.0, `SocrateAI-Scientific-Genetic`, and public BioPython/GUDHI tutorial suites) with `difflib` normalized-code similarity `< 0.85` against every historical test task.
- **Disjoint split & selection discipline:**
  - Deterministic `sha256(task_id) % 5`: `0` → validation (`>= 12` tasks), `1` → frozen extended test (`>= 8` tasks, report-only), `2, 3, 4` → train.
  - Ratchet checkpoint selection evaluates ONLY `val_tasks` (never the 8 historical test tasks and never `extended_test_tasks`).
  - Zero-forgetting gate unchanged (`WikiText Δ <= +0.005`, `LAMBADA Δ <= +0.005`, `||BAV_0^T|| < 1e-5`).
  - Hardware & FinOps gate: local T4 (`>= 4,300 MiB` free VRAM) OR ephemeral self-destructing GCP Spot T4/L4 (`--max-hours 3` via `scripts/run_ephemeral_gcp_spot_posttrain.sh`, outputs synced to private SocrateAI GCS Datalake).
- **Fixed promotion rule:**
  - After training completes, restore the validation-best checkpoint and run `rescore_jepa_x_bio_quantum.py` **once** across seeds `1..5` on the 8 historical test tasks AND once on `extended_test_tasks`.
  - **Met & promoted:** 5-seed mean published composite `>= 89.0` (real pytest local check) AND `extended_test_tasks` pass rate `>=` start checkpoint.
  - **Not met:** report honestly, do not promote, and do not re-run with alternate seeds.

## CHALLENGE-X M4.2 Pre-Registered T4 & RTX 2070 Re-Run Spec (2026-12-14)

**Written and committed before re-running M4.2 on live T4 / RTX 2070 hardware.**

- **Prior T4 half result (`CHALLENGE_X_M42_T4_HALF_RECEIPT_2026-12-13.json`):** `||BAV_0^T|| = 8.3e-7` met, but `RankMe = 18.6 / 15.9` missed the `> 20` gate and `amp_dtype` recorded `None`. RTX 2070 half blocked while `XAVGAMSRV` was unreachable.
- **Code changes locked before re-run (`src/hivemind/jepa/small_case_gpu_validator.py`):**
  - Explicit Turing-safe `torch.amp.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")` on SM 7.5 (`amp_dtype = "float16"` recorded in receipt; `"bfloat16"` on SM `>= 8.0`; `"float32"` on CPU).
  - Spectrally balanced `ker(V_0)` target perturbation (`0.35 / sqrt(rank)`), `eval_samples = 128`, `steps = 48`, `sigreg_weight = 0.08`.
  - Verified on CPU dry-run (`CHALLENGE_X_T4_RTX2070_SMALL_CASE_DRYRUN_RECEIPT.json`): `RankMe = 49.36 / 48.47 > 20`, `||BAV_0^T|| = 3.73e-7`, `0.0%` collapsed dims.
- **Fixed M4.2 pass gates (both hardware roles):**
  1. `amp_dtype == "float16"` (Turing SM 7.5: Tesla T4 & RTX 2070) or `"bfloat16"` (L4/Ada SM 8.9).
  2. `max_p0_annihilation < 1e-5` and `prose_drift_l2 < 1e-5`.
  3. `rankme_effective_dim > 20.0` AND `collapsed_dims_pct == 0.0`.
  4. Peak VRAM strictly within `T4 >= 4,300 MiB` free headroom / `RTX 2070 <= 6,656 MiB` WDDM ceiling.
  5. Two-brick federated fusion orthogonality `mean|cos_ij| < 0.20` and `||BAV_0^T|| < 1e-5`.


## Amendment B2: launch record (17 Dec 2026, written before the run)

Launched on the owner's go-ahead of 17 Dec ("Bio B2 training run on the T4, with the governor and workgen paused ... score it once, with 5 seeds, against Amendment B2's gate").

- **Tasks:** `biolm_b2_task_bank.py` export, sha256 `c3d6ea49770c994c1d6215a44e1ccf27958436c5dce22a94b5c420d0b6fcc3eb`: 12 train, **12 validation**, 12 extended test (pre-flight gate passed on CPU: no contamination with d3e0aeb, max 5-gram Jaccard to historical tests 0.09, length-deconfounded).
- **Start checkpoint:** `jepa_bio_v2_7b_p0.pt`. **Budget:** 4 iterations, 9,000 GPU-seconds (driver defaults). Selection only on the 12 validation tasks; the 8 historical tests are never evaluated during training.
- **Implementation detail added before the run, in service of the registered rule** ("extended test pass rate ≥ start checkpoint"): the driver now also evaluates the **start checkpoint** on the extended test over seeds 1–5 (`extended_test_start_report_only`), with the same seeds and sampling as the final model. Without it the comparison cannot be made.
- **Scoring:** after training, `rescore_jepa_x_bio_quantum.py --domain bio` once, seeds 1–5, on the 8 historical tests.
- **Gate (unchanged):** 5-seed mean published composite ≥ 89.0 **and** extended-test pass rate (turn-2, mean over seeds) ≥ the start checkpoint's. Otherwise **not met**: no promotion, no re-run with other seeds.
- **Known weakness stated now:** v2 was itself selected on the 8 historical tests (5-seed mean 85.48), so a B2 gain over it is measured on tasks that favour the start checkpoint.

## Amendment B2 result (17 Dec 2026, 18:12–22:55 Paris, T4): **NOT MET, not promoted**

Run as registered (commit `c8f075e9`): 12 train / **12 validation** / 12 extended-test tasks, start checkpoint `jepa_bio_v2_7b_p0.pt`, selection only on the 12 validation tasks, the 8 historical tests scored once with seeds 1–5.

| | Value |
|---|---|
| Validation composite, start (iteration 0) | **65.56** (turn-1 7/12, turn-2 7/12, Sym R@5 0.648) |
| Validation composite, iteration 1 | 62.11 (turn-1 6/12, turn-2 7/12, Sym R@5 0.641); no forgetting (WikiText Δ 0.0008, LAMBADA Δ 0.0003) |
| Iteration 2 | not run: iteration 1 alone took 9,952 GPU-s and the 9,000 s budget was reached |
| **Selected** | **iteration 0**, i.e. the start checkpoint: `jepa_bio_b2_7b_p0.pt` equals `jepa_bio_v2_7b_p0.pt` (max weight difference 1.5e-8, rounding only) |
| 5-seed scoring of the 8 historical tests | composite **85.73** (80.98, 85.98, 85.98, 85.98, 89.73); turn-2 pass 7, 7, 7, 7, 8 of 8 |
| Gate (mean ≥ 89.0 and extended test ≥ start) | **not met** |

Reading:
- **The validation selection worked as intended.** With 12 validation tasks, a checkpoint that does not improve validation is not promoted. B1 (3 validation tasks) promoted one that regressed on the tests.
- **No training iteration beat BioLM v2.** The 85.73 here is a second 5-seed measurement of the same weights; the first gave 85.48. Both agree: BioLM v2's real level is about **85.5**, and the 94.84 published earlier was the best of five draws.
- **Measurement noise.** The same weights scored 7.8/12 (before) and 8.8/12 (after) on the extended test with the same seeds, so a single 12-task extended-test comparison cannot decide a promotion between close models. The rule "extended test ≥ start" should be replaced by a paired test over more seeds or tasks.
- **Cost.** 14,682 GPU-s for one iteration: evaluating 12 tasks takes about 16 minutes per seed. A future amendment should cut seeds or samples during selection.
