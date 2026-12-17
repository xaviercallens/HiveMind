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

## R0 result (17 Dec 2026, 06:17–06:33 Paris, T4): measured, Gate 1 **not met**

Ran as registered. The candidate set was rebuilt and relabelled to the same sha256 (`c9ba02c4…`): 63 candidates, 30 pass / 33 fail. 18 of 18 adapter modules loaded. Task-cluster bootstrap with 10,000 resamples over 8 tasks.

| Model | AUROC | 95 % CI |
|---|---|---|
| Base Qwen2.5-Coder-7B (NF4) | **0.754** | [0.558, 0.986] |
| `jepa_rustlm_7b_nf4_p0.pt` (JEPA-RustLM v1) | **0.733** | [0.484, 0.950] |
| Paired Δ, checkpoint − base | **−0.020** | [−0.098, +0.026] |

- The dispatch's Gate 1 (≥ 0.82 with CI_lo ≥ 0.72) is **not met** by either model.
- The RustLM adapter does **not** improve the model's preference for verified code over oracle-rejected near-misses: Δ is slightly negative and not significant.
- As expected, 8 task clusters give very wide CIs.
- Status for Rust: **HOLD**. The baseline is honest and the warm start brings no gain, so training is worthwhile only with more held-out Verus tasks (for validation and for a tighter CI) and an objective that targets near-miss discrimination.

Receipt: `artifacts/experiments/E_JEPAX2_RUST_R0_HONEST_AUROC_2026-12-17.json` (per-candidate scores included).

## Measurement R0-Bio: BioLM baseline (written 17 Dec 2026, before the run)

The instrument is renamed `scripts/build_jepa_x2_oracle_candidates.py`, freeing the path `score_jepa_x2_honest_auroc.py` for PR #1177's statistics contract (see the review on #1177). With `--pairs-jsonl` it also emits the scored candidates in that contract's schema, with a `cluster` column.

- **Candidates:** the 8 held-out BioLM test tasks, 48 candidates, **24 pass / 24 fail**, labelled by executing each task's BioPython/GUDHI harness. Positives: reference, `ast.unparse` reformat, renamed function-local variables, and mutants that the harness accepts. Negatives: the known-wrong code and harness-rejected single-edit mutants. Deduplicated (< 0.85) against train references. sha256 `eb4c308cf2e85bc9…` (`artifacts/experiments/E_JEPAX2_BIO_CANDIDATES_2026-12-17.json`).
- **Models:** base Qwen2.5-Coder-7B (NF4) vs `jepa_bio_v2_7b_p0.pt` (published BioLM v2), loaded exactly as in the BioLM re-score (`STAGE7C_LAYERS`, V0 on WikiText + LAMBADA).
- **Caveats stated before the run:**
  - The v2 loop selected `jepa_bio_v2_7b_p0.pt` **on these same 8 test tasks**, so its AUROC here is optimistic.
  - 24 / 24 just meets the minimum.
  - 8 task clusters give wide CIs.
- **Dispatch target (#1178):** Wave 2 ≥ 0.78. Reported as is, with no selection and no repeat.

## Measurement R0-Quantum: QuantumLM baseline (written 17 Dec 2026, before the run)

- **Candidates:** the 8 held-out QuantumLM test tasks, 50 candidates, **23 pass / 27 fail**, labelled by executing each task's Qiskit 2.6.2 / Stim 1.16 / QuTiP 5.3 harness. sha256 `400f049b42559e91…` (`artifacts/experiments/E_JEPAX2_QUANTUM_CANDIDATES_2026-12-17.json`).
- **Below the 24-per-class minimum, by one.** One test task's reference (and its reformat) was **removed by deduplication**: it is ≥ 0.85 similar to a train reference, the `bell_psi_minus` ↔ `bell_phi_minus` pair flagged in the 13 Dec leakage audit. Adding trivial variants to reach 24 would game the rule, so the measurement runs on this set and is **reported as below the N rule (23 / 27)**.
- **Models:** base Qwen2.5-Coder-7B (NF4) vs `jepa_quantumlm_7b_nf4_p0.pt` (v1; `jepa_quantum_v2_7b_p0.pt` does not exist), loaded as for Rust/Bio.
- **Dispatch target (#1178):** Wave 2 ≥ 0.65. Reported as is, with no selection and no repeat.

## R0-Bio and R0-Quantum results (17 Dec 2026, T4, as registered)

Both candidate sets were rebuilt to the registered sha256 (Bio `eb4c308c…` 24/24, Quantum `400f049b…` 23/27). 18/18 adapter modules were loaded in each run. Task-cluster bootstrap with 10,000 resamples over 8 tasks.

| Domain | Base AUROC [95 % CI] | Checkpoint AUROC [95 % CI] | Paired Δ [95 % CI] | Dispatch Wave 2 |
|---|---|---|---|---|
| Bio (BioLM v2) | 0.606 [0.475, 0.817] | **0.662** [0.527, 0.827] | **+0.056** [−0.020, +0.125] | ≥ 0.78: **not met** |
| Quantum (QuantumLM v1) | 0.734 [0.640, 0.852] | **0.731** [0.655, 0.835] | **−0.003** [−0.035, +0.034] | ≥ 0.65: the threshold is passed, but equally by the base model; below the N rule (23 positives) |
| Rust (RustLM v1, above) | 0.754 [0.558, 0.986] | 0.733 [0.484, 0.950] | −0.020 [−0.098, +0.026] | ≥ 0.78: **not met** |

**Reading:**
- None of the three warm-start adapters significantly improves the model's preference for oracle-verified code over near-misses.
- Bio shows the only positive trend (+0.056). Its CI includes 0, and it is optimistic because v2 was selected on these test tasks.
- Next useful step: a training stage per domain with ≥ 12 validation tasks (PR #1181 adds 24 Rust and 24 Quantum tasks). Each must be pre-registered as an amendment, with the result scored on the held-out tasks by this instrument.
