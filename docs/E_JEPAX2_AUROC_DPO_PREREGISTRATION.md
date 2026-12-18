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
