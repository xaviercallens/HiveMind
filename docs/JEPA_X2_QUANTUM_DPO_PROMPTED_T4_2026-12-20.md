# JEPA-X² quantum near-miss DPO with prompts, T4 (2026-12-20)

Verdict of the held-out gate (#1223): **MET**, adapter registered as promotable. One domain, one seed.

Same data and settings as Wave-2B quantum, but every pair now carries its task prompt (Wave-2B trained with empty prompts).
7B NF4 LoRA, norm_dpo, 400 steps, 13:36-13:54 UTC.

Held-out: 23 clusters never trained on (122 valid / 62 invalid candidates), cluster bootstrap 10,000, adapter vs the same model with the adapter disabled.

| comparison | AUROC | delta (95 % CI) |
|---|---|---|
| adapter vs base | 0.729 vs 0.518 | +0.211 [+0.150, +0.305] |
| adapter vs length-only score | 0.729 vs 0.642 | +0.087 [+0.016, +0.161] |
| length-matched subset (96 items) | 0.752 vs 0.618 | +0.133 [+0.090, +0.193] |

Limits:
- **What is measured.** AUROC measures ranking of oracle-valid against near-miss candidates. It says nothing about generation quality (Pass@k), and is not checked on lean4 / biolm / seclm.
- **Cluster independence.** Two held-out clusters are the same task in two banks (`q_test_bell_psi_minus`, `qb2_val_bell_psi_minus`), so the clusters are not fully independent and the CI is slightly optimistic.
- **Length.** The margin over the length-only score is small: its lower bound is +0.016.
- **Promotion scope.** No served model was changed. "Promotable" refers to the registry only.

## Rust (rust_verus), same settings, 14:35-14:50 UTC

Verdict: **MET**. Held-out: 22 clusters never trained on (63 valid / 119 near-miss).

| comparison | AUROC | delta (95 % CI) |
|---|---|---|
| adapter vs base | 0.860 vs 0.719 | +0.141 [+0.096, +0.180] |
| adapter vs length-only score | 0.860 vs 0.535 | +0.325 [+0.194, +0.480] |
| length-matched subset (72 items) | 0.896 vs 0.746 | +0.150 [+0.103, +0.187] |

Length explains almost nothing here (length-only AUROC 0.535). Same limits as above: one seed, ranking not generation.

## Bio (B2 oncology), same settings plus `--grad-checkpoint`, 14:58-15:20 UTC

Two earlier attempts were stopped by the 4,300 MiB VRAM floor (3,779 and 3,815 MiB free); with gradient checkpointing
(same gradients, #1223) the minimum free VRAM was 7,979 MiB. Verdict: **MET**. Held-out: 23 clusters (137 valid / 94 near-miss).

| comparison | AUROC | delta (95 % CI) |
|---|---|---|
| adapter vs base | 0.726 vs 0.492 | +0.234 [+0.169, +0.314] |
| adapter vs length-only score | 0.726 vs 0.540 | +0.186 [+0.087, +0.328] |
| length-matched subset (134 items) | | +0.131 [+0.059, +0.229] |

## Summary of the three domains
All three adapters trained with prompts pass the held-out gate; the same pipeline without prompts (Wave-2B) could not be evaluated.
One seed each; ranking of candidates, not generation; not checked against lean4 / biolm / seclm regressions.
