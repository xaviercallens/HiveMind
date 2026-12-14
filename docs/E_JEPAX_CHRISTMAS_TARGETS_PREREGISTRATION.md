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
