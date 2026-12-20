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
