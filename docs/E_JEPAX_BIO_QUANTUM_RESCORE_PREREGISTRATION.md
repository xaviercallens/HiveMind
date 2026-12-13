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
