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
