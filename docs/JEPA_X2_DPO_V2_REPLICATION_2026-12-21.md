# JEPA-X² near-miss DPO: replication on corrected data (2026-12-21)

**Verdict: the 20 December gains did not replicate.** Quantum and bio were retrained with the same recipe on corrected data (`candidates_v2`: length bias between valid and near-miss candidates removed; no held-out cluster of the second evaluation wave used in training) and re-evaluated with the same protocol (held-out clusters, cluster bootstrap, 10,000 resamples, length-only control, length-matched subset). The pre-stated held-out gate returned `NOT_MET` in both. `rust_verus` was not re-run.

Setup (unchanged): `Qwen2.5-Coder-7B-Instruct` NF4 + LoRA, length-normalised reference-anchored DPO (`norm_dpo`), 400 steps, one seed. Score = mean per-token log-probability of the code given the task prompt. "Base" = same model with the adapter disabled.

## Results (AUROC; Δ with 95 % cluster-bootstrap CI)

| Domain | Run | Held-out clusters; valid / near-miss | Adapter | Base | Δ vs base | Length-only AUROC | Δ vs length-only | Length-matched Δ | Gate |
|---|---|---|---|---|---|---|---|---|---|
| quantum | v1 (2026-12-20) | 23; 122 / 62 | 0.729 | 0.518 | +0.211 [0.150, 0.305] | 0.642 | +0.087 [0.016, 0.161] | +0.133 [0.090, 0.193] (n=96) | MET |
| quantum | **v2 (2026-12-21)** | 46; 200 / 280 | 0.578 | 0.471 | +0.107 [0.019, 0.198] | 0.631 | −0.053 [−0.195, 0.107] | +0.071 [0.035, 0.109] (45 clusters, 90/90) | **NOT_MET** |
| bio | v1 (2026-12-20) | 23; 137 / 94 | 0.726 | 0.492 | +0.234 [0.169, 0.314] | 0.540 | +0.186 [0.087, 0.328] | +0.131 [0.059, 0.229] (n=134) | MET |
| bio | **v2 (2026-12-21)** | 42; 221 / 240 | 0.606 | 0.600 | +0.006 [−0.081, 0.096] | 0.500 | +0.106 [−0.024, 0.238] | +0.046 [0.011, 0.088] (38 clusters, 112/112) | **NOT_MET** |
| rust_verus | v1 (2026-12-20) | 22 (26 resampled); 63 / 119 | 0.860 | 0.719 | +0.141 [0.096, 0.180] | 0.535 | +0.325 [0.194, 0.480] | +0.150 [0.103, 0.187] (n=72) | MET |
| rust_verus | v2 | not run | – | – | – | – | – | – | – |

## Reading

- The v1 gain (+0.14 to +0.23 over base) is not reproduced on length-balanced, decontaminated training data.
- Best current estimate of the effect: small. Quantum: about +0.11 over base, with the interval against a length-only score including 0 (the length-only score is the better ranker by point estimate). Bio: none (+0.006, CI spans 0).
- The v1 `MET` results should be read as single-seed results on data with a length shortcut and possible overlap with held-out tasks, not as a confirmed improvement. rust_verus v1 is unreplicated, not refuted.
- Limits unchanged: the evaluation ranks candidates, it does not measure generation (Pass@k); one seed per domain; no regression check on `lean4`, `biolm`, `seclm`; no served model changed. The v2 length-matched intervals exclude 0 in both domains, but the gate also requires the CI against the length-only score to exclude 0. Gate reasons recorded in the receipts: quantum, "delta CI lower bound vs length-only baseline <= 0"; bio, "delta CI lower bound vs base <= 0" and "delta CI lower bound vs length-only baseline <= 0".
- No claim in the repository that the adapters improve generation is supported by these receipts.

## Receipts (`artifacts/experiments/`)

| File | SHA-256 |
|---|---|
| `E_JEPAX2_QUANTUM_DPO_V2_HELDOUT_EVAL_2026-12-21.json` | `a4959f65b9c85b461897dc8a0ffb3aa0072e7a1e110ca9994d47e17b8f939eb3` |
| `E_JEPAX2_QUANTUM_DPO_V2_RECEIPT_2026-12-21.json` | `707e0352148ba029d2ae83202f9b6db45beaa438aa748ff979f9d809da1a2116` |
| `E_JEPAX2_BIO_DPO_V2_HELDOUT_EVAL_2026-12-21.json` | `3819a7bd6b991b94ecfcb140abf1e6f2d346aa574b3d2b9b13c8976726910031` |
| `E_JEPAX2_BIO_DPO_V2_RECEIPT_2026-12-21.json` | `b88569e2a80cd6bbc097cf5c8aac947e649bb7edacb3d4b7f1761de4e6f61096` |

v1 receipts: `E_JEPAX2_{QUANTUM,RUST,BIO}_DPO_PROMPTED_{RECEIPT,HELDOUT_EVAL}_2026-12-20.json` and `docs/JEPA_X2_QUANTUM_DPO_PROMPTED_T4_2026-12-20.md`.

Papers updated with a "Replication on corrected data (21 December 2026)" paragraph inside their existing December 2026 update section: `paper/jepa_lean4_lecun_tribute`, `paper/hivemind_jepa_evolution`, `paper/jepa_x_foundation_suite`, `paper/jepa_quantumlm`, `paper/jepa_rustlm`, `paper/jepa_biolm`. Titles, abstracts, versions, dates and Zenodo DOIs are unchanged; nothing is staged for Zenodo.
