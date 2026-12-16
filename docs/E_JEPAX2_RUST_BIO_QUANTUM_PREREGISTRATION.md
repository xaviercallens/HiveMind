# JEPA-X² T4 campaign: Rust → Bio → Quantum, honest AUROC (pre-registration, 16 Dec 2026)

Campaign dispatched by Antigravity in PR #1173, executed by the Claude Code T4 session. Written **before** any measurement below.

## Instrument: `scripts/score_jepa_x2_honest_auroc.py`

The domain oracle verifiers grade single solutions and compute no AUROC (review on #1173). This scorer:
- builds candidates on the held-out **test** tasks only;
- labels each one with the **real oracle**;
- drops any candidate with char 5-gram Jaccard ≥ 0.85 to a train-task reference;
- scores each candidate by the mean per-token log-probability of its body given the task prompt;
- reports AUROC (oracle-pass vs oracle-fail) with a **task-cluster bootstrap** 95 % CI (10,000 resamples), plus the **paired** Δ checkpoint − base on the same resamples.

## Measurement R0: Rust/Verus baseline (no training)

- **Candidates:** 8 held-out Verus test tasks, 63 candidates, **30 oracle-pass / 33 oracle-fail** (Verus + Z3). Positives: reference, alpha-renamings, reflowed body, renamed locals. Negatives: the known-wrong body, plus single-edit mutants that the oracle rejects; the 8 mutants that the oracle accepts count as positives. Candidate set sha256 `c9ba02c4989be4df4aceb70cd8548d0a83af6447d6a2e2827dd75b2681c92021` (`artifacts/experiments/E_JEPAX2_RUST_CANDIDATES_2026-12-16.json`).
- **Models:**
  - base Qwen2.5-Coder-7B-Instruct (NF4);
  - warm-start `jepa_rustlm_7b_nf4_p0.pt` (v1). The dispatch's `jepa_rust_verus_v2_7b_p0.pt` exists neither on HF nor on disk.
  - The adapter is loaded exactly as trained: `STAGE7C_LAYERS`, rank 32, V0 calibrated on WikiText-2 + LAMBADA; the run refuses if no module matches.
- **Reported as is:** base AUROC, checkpoint AUROC, paired Δ, with CIs. No selection and no repeat.
- **Dispatch gates:** Gate 1 ≥ 0.82 with CI_lo ≥ 0.72; target ≥ 0.88 with CI_lo ≥ 0.80.
- **Expected limitations, stated before running:**
  - With 8 task clusters the bootstrap CI will be wide, so CI_lo ≥ 0.72 may be out of reach whatever the point estimate.
  - Log-likelihood favours short, frequent token sequences. A mutant one character away from the reference will score close to it, so this AUROC measures how strongly the model prefers verified code over near-misses, which is a hard test.

## Rust training stage (not yet registered)

Only 8 train tasks exist, fewer than the ≥ 12 validation tasks required by the anti-overfitting rule (lesson of BioLM B1). A training amendment must first add held-out Verus tasks for validation, with selection on validation only. It will be written before any training.
