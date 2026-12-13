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
