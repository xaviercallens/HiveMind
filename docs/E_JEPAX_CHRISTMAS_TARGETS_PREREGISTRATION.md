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

## Run 4: LeanLM order-sensitive pooling (Agora Hermes wave 2), written 17 Dec 2026 23:40, before the run

Script `scripts/run_jepa_leanlm_run4_order_sensitive_t4.py` (PR #1177), driven by the Agora Hermes dispatch (#1178). It attacks the one failure Run 3 could not move: `tactic_reverse` stayed at chance (control 0.482, treatment 0.493) because the encoder mean-pools tokens, which cannot see step order.

- **Arms:** `control` and `treatment`, both Run 8F (1.54B, seed 20261202), both with `mean_last_hybrid` pooling and **1,000 steps** (Run 3: 400). They differ only in the negatives: control keeps Run 8's negatives, treatment uses 50 % Run 8 and 50 % trap v3 families.
- **Confound, stated before the run:** both arms change pooling **and** steps relative to Run 3, so the gain over Run 3 mixes the two. Only control vs treatment isolates the negatives. Run 3's control (0.638 overall, mean pooling, 400 steps) is an external reference, not a matched control.
- **Test set:** the same 192 unseen trap v3 traps as Run 3 (Run 8 `eval` split, three families), so the numbers are directly comparable. No selection: the final milestone (step 1,000) is the result; one seed, no repeat.
- **Gate (from the PR, fixed here), on the treatment arm:**
  1. overall AUROC ≥ 0.72;
  2. `tactic_reverse` AUROC ≥ 0.65;
  3. CVE DPO reward AUROC not more than 0.02 below Run 3's control (0.850);
  4. WikiText and LAMBADA NLL drift ≤ +0.005, and ‖BAV₀ᵀ‖ < 1e-5.
- **And a control check I add:** treatment − control ≥ +0.05 overall, otherwise the negatives did not help beyond pooling and steps.
- **Budget:** two arms at about 2.3 GPU-hours each (Run 3: 54 min for 400 steps), about 4.6 h in total. The dispatch's estimate of 2.5 h for both arms is too low. HiveMind's GPU users stay paused for the window and are restored automatically.
- "Not met" is a plausible outcome and will be reported as such, with no second run.

## Run 4 result (17–18 Dec 2026, 23:37–03:53 Paris, T4): **gate NOT MET**, real progress over Run 3

Both arms ran as registered: Run 8F, `mean_last_hybrid` pooling, 1,000 steps, final milestone, no selection, one seed. Test set: the same 192 unseen trap v3 traps as Run 3. CIs are 95 % (Hanley-McNeil).

| | Run 3 control (mean, 400 steps) | Run 4 control | Run 4 treatment |
|---|---|---|---|
| Overall AUROC | 0.638 [0.582, 0.693] | **0.698** [0.646, 0.750] | **0.704** [0.652, 0.756] |
| `swap_nearest` | 0.703 | 0.789 | 0.789 |
| `lemma_subst` | 0.613 | 0.633 | **0.644** |
| `tactic_reverse` | 0.482 | 0.554 | 0.553 |
| CVE DPO reward AUROC | 0.850 | 0.914 | 0.914 |
| CVE pair accuracy | 92.5 % | 96.0 % | 96.5 % |
| WikiText / LAMBADA NLL drift | −0.0004 / −0.0005 | −0.0008 / −0.0017 | −0.0002 / −0.0020 |

Registered gate (treatment): overall ≥ 0.72 → **0.704, no**; `tactic_reverse` ≥ 0.65 → **0.553, no**; CVE AUROC drop ≤ 0.02 → **+0.064, yes**; prose drift ≤ +0.005 → yes. Treatment − control ≥ +0.05 → **+0.006, no**. **Not met.** No repeat run, as registered.

Reading:
- Training longer and/or pooling the last token with the mean lifted the unseen-trap AUROC by about 0.065 and CVE preference with it, with no forgetting. Run 3's control was still climbing at 400 steps, and this confirms it.
- Trap-family negatives again add nothing beyond the control (+0.006). The gain is not from the negatives.
- `tactic_reverse` moved from chance to 0.55 but is still far from the 0.65 gate. The hybrid pooling's reversal sensitivity (0.91 in the probe) did not translate into a usable detector at the AUROC level.
- Pooling and steps changed together, so which of the two drove the gain is not separated by this design.
- **Christmas target (overall ≥ 0.70, `lemma_subst` ≥ 0.60, ≥ +0.05 over a control):** met on the first two (0.704, 0.644; the CI [0.652, 0.756] still contains 0.70); on the third only against Run 3's non-matched control (+0.066), not against the matched Run 4 control (+0.006). Reported as **partially met, with that caveat**.

Receipts: `E_JEPAX_RUN4_ORDER_SENSITIVE_CONTROL_2026-12-18.json`, `E_JEPAX_RUN4_ORDER_SENSITIVE_TREATMENT_2026-12-18.json`.

## Run 5: LeanLM order-sensitive pooling, 2,000 steps (written 18 Dec 2026 22:40, before the run)

Motivation: in Run 4 the unseen-trap AUROC was still rising at the last evaluation (control 0.6857 → 0.6978 and treatment 0.7008 → 0.7039 between steps 800 and 1,000), and the trap-family negatives added only +0.006. The cheapest next question is whether more steps close the gap to the registered Run 4 gate (overall ≥ 0.72). No code changes: `scripts/run_jepa_leanlm_run4_order_sensitive_t4.py` with `--steps 2000`.

- **Arm:** `treatment` only (the arm the Run 4 gate was written for), `mean_last_hybrid` pooling, 2,000 steps, seed 20261202, same 192 unseen trap v3 traps, final milestone, no selection, one run. **Separate output directory** (`run11_longer_steps`) so Run 4's receipts and checkpoints are not touched.
- **Gate (same as Run 4, fixed here):** overall ≥ 0.72 and `tactic_reverse` ≥ 0.65 and CVE reward AUROC not more than 0.02 below Run 3's control (0.850) and prose NLL drift ≤ +0.005 with ‖BAV₀ᵀ‖ < 1e-5.
- **Reading rule:** the AUROC at each 200-step milestone is reported, so the curve from step 1,000 to 2,000 can be compared with Run 4's. A rise of less than 0.01 between steps 1,000 and 2,000 is reported as a plateau.
- **Budget:** about 4.5 GPU-hours (Run 4: about 2.1 h per 1,000 steps). HiveMind's GPU users are paused for the window and restored automatically. No repeat; "not met" will be reported as such.
- **Limit stated now:** one seed, 192 traps (CI about ±0.05); a difference of a few hundredths from Run 4 is inside the noise, which is why the registered reading is the milestone curve and the gate, not a point comparison.

## Run 5 result (18 Dec 22:35 – 19 Dec 02:40 Paris, T4, 4.0 GPU-hours): **gate NOT MET; the curve has plateaued**

Run as registered (commit `bfef9420`): treatment arm, `mean_last_hybrid`, 2,000 steps, seed 20261202, same 192 unseen trap v3 traps, final milestone, one run, separate output directory.

| | Run 4 treatment (1,000 steps) | Run 5 (2,000 steps) |
|---|---|---|
| Overall AUROC | 0.704 [0.652, 0.756] | **0.715** [0.664, 0.766] |
| `swap_nearest` | 0.789 | 0.800 |
| `lemma_subst` | 0.644 | 0.666 |
| `tactic_reverse` | 0.553 | 0.571 |
| CVE reward AUROC / pair accuracy | 0.914 / 96.5 % | **0.944** / 98.0 % |
| WikiText / LAMBADA NLL drift | −0.0002 / −0.0020 | **+0.0047** / −0.0033 |
| RankMe | 110.0 | 110.3 |

Milestone curve, overall AUROC every 200 steps: 0.652, 0.689, 0.685, 0.702, 0.718, 0.713, 0.715, 0.718, **0.720** (step 1,800), 0.715. `tactic_reverse` ranged 0.46–0.58 throughout; WikiText drift rose at nearly every milestone, from −0.0007 to +0.0047.

Registered gate: overall ≥ 0.72 → **0.715, no** (best milestone 0.720 at step 1,800, also below); `tactic_reverse` ≥ 0.65 → **0.571, no**; CVE AUROC not more than 0.02 below 0.850 → yes (+0.094); prose drift ≤ +0.005 → yes, by 0.0003; ‖BAV₀ᵀ‖ < 1e-5 → yes (4.4e-7 at the last printed milestone). **Not met.** No repeat.

Reading rule applied: the rise from step 1,000 (0.718) to step 2,000 (0.715) is below 0.01, so this is reported as a **plateau**, at about 0.715–0.72.

Consequences:
- **More steps will not reach 0.72 and cannot be afforded:** the AUROC does not rise any more, and the WikiText drift is 0.0003 from the zero-forget limit. Any further gain has to come from the method, not from training time.
- **Order sensitivity is not delivered by the pooling alone:** `tactic_reverse` stays near 0.57 although the pooled representation reacts to reversal in a probe (0.91). A model that reads tactic order needs a different signal (for example a loss on reversed-step pairs, or a sequence-level head).
- **Christmas target for LeanLM (overall ≥ 0.70, `lemma_subst` ≥ 0.60, ≥ +0.05 over a control):** the point estimates (0.715, 0.666) meet the first two, but the lower CI bound of the overall figure (0.664) is under 0.70, and the +0.05 holds only against Run 3's non-matched control (+0.077), not against a matched control. Reported as **partially met, not statistically established**.
- Run 4's CVE result improved too (0.944), with no loss of pair accuracy.

Receipt: `E_JEPAX_RUN5_ORDER_SENSITIVE_2000_STEPS_2026-12-19.json`.
