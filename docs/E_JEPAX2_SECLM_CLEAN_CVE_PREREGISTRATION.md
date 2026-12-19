# SecLM CVE DPO on a clean split: pre-registration (19 Dec 2026, written before any GPU run)

## Question

The published SecLM 7B CVE reward AUROC (0.9375) is **0.926 [0.897, 0.951]** on the 145 test pairs that have no near-duplicate (≥ 0.7 character 5-gram similarity) in the training split (audit of 13 Dec). Christmas target: **≥ 0.94 on those 145 pairs**, with no loss of generation.

## Clean split (CPU, built 19 Dec 07:50 Paris, `E_JEPAX2_SECLM_CLEAN_CVE_CACHE_2026-12-19.json`)

- Training pairs: 3,730 → **3,332** after dropping every training pair whose prompt or chosen code is ≥ 0.7 similar to any **validation or test** pair (398 dropped).
- Validation: 200 pairs (selection only). Test: 200 pairs, of which **145 clean** against the original training split (the same definition as the 13 Dec audit).
- The 145-pair figure is the primary measure; the 200-pair figure is reported beside it.

## Method (`scripts/train_seclm_clean_cve_dpo.py`, branch `feat/jepax2-seclm-clean-cve`)

- Start: `jepa_seclm_7b_nf4_p0.pt` (the published SecLM 7B adapter), same backbone, adapter layers and ker(V₀) calibration as the published run.
- Token-level DPO with the **base model as reference** (adapters off), exactly the implicit reward of the published metric; β 0.10; chosen-NLL anchor **1.0**; lr **1e-5**; 160 steps, 2 pairs per step, seed 20261219; validation AUROC every 40 steps; best state selected on **validation** only (improvement must exceed 0.003).
- The published run's extra losses (SFT every 4 steps, GradCache uniformity) are **not** included: this stage is the DPO refresh alone, so that its effect on generation is attributable.

## Gate (fixed now; all must hold for "usable")

1. Selected on validation, and the zero-forget gate: ‖BAV₀ᵀ‖ < 1e-5, WikiText and LAMBADA NLL drift ≤ +0.005.
2. **Clean-145 test AUROC ≥ 0.94** (the Christmas target).
3. Paired pair-bootstrap Δ (trained − start) on the clean 145 pairs has CI lower bound **> 0**.
4. **Generation not regressed:** real ASan/PoC Pass@8 on the 8 SecLM test tasks, trained solves at least as many tasks as the start minus 1 (the same tolerance as the pass-rate checks above; the start is measured in the same run, same seed).

Criterion 2 alone is reported as **met / not met**; the stage is "usable" only if 1, 3 and 4 hold as well. The result will say so either way.

## Budget and reporting

- One training run, about 45 minutes on the T4 (160 steps × 2 pairs of 7B forward and backward passes, plus the reference and scoring passes) and one generation check for each state.
- No repeat with other seeds or steps. "Not met" is reported as such, with the clean-145 numbers and the generation numbers side by side.
- Limits stated now: the clean test is 145 pairs (CI about ±0.02 at this AUROC); the start checkpoint was refined after a look at the 200 test pairs, so its published figure is optimistic; the generation check uses 8 tasks, which is coarse (one task = 12.5 points of pass rate).

## Result (19 Dec 2026, 07:00–08:07 Paris, T4, as registered): **NOT USABLE**

Run as registered (commit `e0a7f5ff`): 160 steps, lr 1e-5, chosen-NLL anchor 1.0, seed 20261219, 3,332 clean training pairs, selection on the 200 validation pairs. Best validation state at step 120 (validation AUROC 0.9286 at step 0 → 0.9353 at step 160, the last state was not selected as it did not beat the best by 0.003 at its point of selection; the step-120 state was kept).

| | Start (SecLM 7B) | Trained (step 120) | Paired Δ, 95 % CI |
|---|---|---|---|
| **145 clean test pairs (primary)** | 0.9257 [0.896, 0.952] | 0.9226 [0.892, 0.951] | −0.003 [−0.018, +0.012] |
| 200 test pairs | 0.9375 [0.915, 0.957] | 0.9363 [0.913, 0.957] | −0.001 [−0.013, +0.010] |

Gates: clean AUROC ≥ 0.94 → **no**; Δ CI lower bound > 0 → **no**; zero-forget → **yes** (‖BAV₀ᵀ‖ 4.9e-7, WikiText −0.0004, LAMBADA −0.0008); generation ASan/PoC Pass@8 → 1 of 8 against 2 of 8 at the start, which is **within** the registered tolerance of one task, so the rule reports "not regressed". Overall verdict: **not usable**, and no checkpoint is kept.

Reading:
- The clean-split refresh did not move the CVE AUROC: the model is at its published level, and the 0.94 target was not reached on the clean pairs. The difference from the published 0.9375 is the leakage effect measured in the 13 Dec audit, not a gain that was lost.
- The generation check dropped from 2 to 1 task. The registered tolerance accepts this, but it is the single number that most argues against this stage, and 8 tasks cannot separate a one-task change from noise. Stated as is.
- Not repeated, as registered. The SecLM CVE target stays open; a next attempt needs a different signal than the same DPO objective.

Receipt: `E_JEPAX2_SECLM_CLEAN_CVE_RESULTS_2026-12-19.json` (per-pair rewards included).
