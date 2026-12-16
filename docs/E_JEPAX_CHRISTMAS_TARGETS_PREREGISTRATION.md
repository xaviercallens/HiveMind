# JEPA-X Christmas targets and today's runs (written 14 Dec 2026, before any run of the day)

Owner approval: "Oui remplace et commence dès aujourd'hui la GPU est pour toi" (14 Dec, in reply to the target table).

## Targets for 25 Dec 2026 (replace the earlier ones)

Every target is measured on examples not used for selection, with model selection on validation and 5 seeds where the measure is stochastic.

| Specialist | Today | Target |
|---|---|---|
| LeanLM, trap v3 AUROC | 0.6085 [0.554, 0.665] | ≥ 0.70 overall, and lemma substitution ≥ 0.60 (today 0.485) |
| SecLM, CVE AUROC on the 145 deduplicated pairs | 0.9257 [0.897, 0.951] | ≥ 0.94 |
| BioLM, composite, 5-seed mean | 85.48 | ≥ 88, selected on at least 12 validation tasks |
| QuantumLM, composite, 5-seed mean | 51.41 (15 points are file-presence checks) | ≥ 45 once those checks are replaced by real tests |
| PhysLM, composite, 5-seed mean | 90.55 (single draw) | ≥ 85 |
| CHALLENGE-X M4.2 | RankMe 18.6 / 15.9 | RankMe > 20 (unchanged) |

## Run 1: PhysLM re-score (no training)

- `scripts/rescore_jepa_x_bio_quantum.py --domain phys` on `jepa_phys_v2_7b_p0.pt`, seeds 1–5, 8 samples and 4 repairs, as for BioLM and QuantumLM.
- Gate: mean of the published composite ≥ 85.0. Scored once.
- Caveat known before the run: the v2 loop selected this checkpoint on these same 8 test tasks, so the figure is optimistic even when met.

## Run 2: CHALLENGE-X M4.2, T4 half, second attempt

- What M4.2 actually is, found while preparing this run: the "brick" is a **synthetic linear regression** (random d-dimensional inputs, a random frozen matrix, a planted rank-8 update, 64 evaluation samples). It is a pipeline and orthogonality check, not a model. RankMe is measured on 64 prediction vectors and depends largely on the construction of the problem.
- The float16 autocast declared by the gate's precision policy is not used by the training loop (it runs in float32).
- One change, fixed now: `--d-model 256` (the next power of two). Steps (32), rank, seeds (42, 137) and gates are unchanged.
- One run, reported whatever the result. No further width or step search. Passing is **not** evidence about any JEPA model.
- Proposal for the owner, not applied: redefine M4.2 on a real P0 adapter of a real backbone.

## Later today, pre-registered separately before it starts

LeanLM training against the four trap v3 families, with families generated from train theorems only and selection on a validation split disjoint from the 199 held-out theorems.

## Results of the morning runs (14 Dec)

- **PhysLM re-score: MET.** 5 seeds on the 8 test tasks: 81.91, 81.91, 90.66, 90.66, 90.66. Mean **87.16**, gate ≥ 85. The local project checks pass (real pytest). Caveat as registered: the checkpoint was chosen on these same 8 tasks. Receipt: `E_JEPAX_PHYSLM_RESCORE_2026-12-14.json`.
- **M4.2 second attempt (d_model 256): NOT MET.** RankMe 18.09 and 18.56, against > 20. The orthogonality gates passed (‖BAV₀ᵀ‖ ~ 1e-6). RankMe barely moved with the width (18.6 → 18.1), as expected for a synthetic problem. One run, as registered; no further search. Receipt: `CHALLENGE_X_M42_T4_D256_RECEIPT_2026-12-14.json`.
- Another session's PR #1160 re-defines the M4.2 evaluation (128 evaluation samples, a rebalanced target) so that RankMe reaches 49 on CPU. That changes the test, not the model; it should be read as a different gate and not as this one being met.

## Run 3: LeanLM trap v3 training (written 14 Dec 17:05, before the run)

Motivation: the audit in PR #1160 (`E_JEPAX_RUN6F_V2_SPLIT_OVERLAP_AUDIT_2026-12-14.json`) shows that about 92 % of the v2 benchmark theorems were in Run 6F's training pool, so trap v3 = 0.6085 on the v2 encoder is an upper bound. This run therefore tests on theorems the encoder never trained on.

- **Script:** `scripts/run_jepa_leanlm_trap_v3_t4.py`. Both arms are `Run8F_15B_HypersphericalUniformity_GradCache16_DualP0` (1.54B, same seed 20261202, 400 steps, lr 1.6e-4, uniformity 0.8, same data), through Run 8's own `main`, with an output directory of its own. Run 8's progress, receipts and checkpoints are not touched.
- **Test traps:** 192 (64 per family: `swap_nearest`, `lemma_subst`, `tactic_reverse`) from Run 8's `eval` split (6 % of the corpus by `sha256(signature)`, never in training). Validation traps (threshold only): 64, from the `holdout` split. `stmt_mutation` is not in this run: the in-process evaluator uses one signature for both the valid and the trap pair.
- **Control:** Run 8's original negative generator. **Treatment:** negatives drawn from the same three families applied to *training* theorems (nearest-signature proof among 48 random candidates, one identifier replaced by one from another proof, tactic lines reversed), chosen uniformly.
- **No selection:** the final milestone (step 400) is the result. Milestones are reported for information.
- **Gate (treatment):** trap v3 AUROC ≥ 0.70 overall **and** `lemma_subst` ≥ 0.60 **and** treatment − control ≥ 0.05 overall (so that a gain from the shared 8F setup alone does not count). Zero-forgetting as in Run 8 (WikiText and LAMBADA deltas ≤ 0.005).
- **Budget:** two arms, about 1.2 GPU-hours each; no repeat. "Not met" is a plausible outcome and will be reported as such.

## Run 3 result (16 Dec 2026, 16:27–18:14 Paris, T4): **NOT MET**

Both arms ran as registered: 400 steps each, final milestone, no selection. Test set: 192 trap v3 traps from Run 8's `eval` split, which the encoder never trained on. CIs are 95 % (Hanley-McNeil, 192 vs 192).

| | Untrained base | Control (Run 8 negatives) | Treatment (trap v3 negatives) |
|---|---|---|---|
| Overall AUROC | 0.548 | **0.638** [0.582, 0.693] | **0.637** [0.582, 0.692] |
| `swap_nearest` | 0.611 | 0.703 | 0.708 |
| `lemma_subst` | 0.512 | 0.613 | 0.598 |
| `tactic_reverse` | 0.466 | 0.482 | 0.493 |
| CVE DPO pref. acc / AUROC | — | 92.5 % / 0.850 | 91.0 % / 0.810 |
| WikiText / LAMBADA NLL drift | — | −0.0004 / −0.0005 | −0.0006 / −0.0005 |

Gate: treatment ≥ 0.70 (0.637, no), `lemma_subst` ≥ 0.60 (0.598, no), and treatment − control ≥ 0.05 (−0.001, no). **Not met.** No repeat run, as registered.

Reading:
- Run 8F training lifts trap detection on unseen theorems by about +0.09 over the untrained base. Training on trap-family negatives adds nothing beyond that.
- `tactic_reverse` stays at chance in every arm. The encoder mean-pools token states, so reversing tactic lines barely moves the embedding: an architectural limit, not a data one.
- A next attempt would need an order-sensitive representation (positional or last-token pooling, or a tactic-sequence encoder) and a new pre-registration.

Receipts: `E_JEPAX_RUN3_TRAP_V3_CONTROL_2026-12-16.json`, `E_JEPAX_RUN3_TRAP_V3_TREATMENT_2026-12-16.json`.
