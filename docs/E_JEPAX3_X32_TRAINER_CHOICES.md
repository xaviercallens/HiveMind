# E17 / X3-2 trainer: choices the pre-registration leaves open (needs owner confirmation)

Code: `scripts/jepax3_x32_trainer.py`, tests: `tests/test_jepax3_x32.py`. It implements
`docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md` with its Amendment 1. Neither text was edited.
Each choice below is fixed in a named constant and copied into every receipt under `constants`. **Nothing has been trained on the GPU.**
The owner should confirm or change these choices before the "go". After the go they do not change.

## Status at the time of writing (2026-12-20)

- **A real launch today ends NOT RUN.** The X3-0 baseline receipt
  (`artifacts/experiments/E_JEPAX3_GOODVIEWS_X3_0_BASELINE_*.json`) does not exist. The script checks this first and stops
  before it loads data or touches the GPU (A5, §5).
- The A3/A4 filter reproduces the G0' receipt exactly. The counts are train 40,789 renderings / 2,112 classes, val 2,535 / 128,
  test 2,282 / 120, with `stabilizer-2-v7` dropped from test. The views and tokenizer SHA-256 match too. A real run checks all
  of this again and stops (NOT RUN) on any mismatch.
- Disclosure: two earlier smoke runs on 2026-12-20, before the fix above, encoded two real val and two real test family
  instances with a 40-step, 64-wide toy model (CPU). Nothing was selected or decided from them, and their outputs were deleted.
  Since then, smoke uses train data only.
- Arm C: 39,094 of the 46,322 X3-1 pairs keep both ends after the filter. Their indices are lines of the unfiltered `views.jsonl`.

## Open choices

| # | Topic | Choice (constant) | Why this one |
|---|---|---|---|
| 1 | SIGReg coefficient | `SIGREG_LAMBDA = 0.05`. Loss = (1 - λ) · pred + λ · SIGReg, the same in all arms | LeJEPA default |
| 2 | SIGReg implementation | Epps-Pulley test of random 1-D projections against N(0, 1): 256 unit directions per step, 17 knots on [-5, 5], weight exp(-t²/2), trapezoid rule, times N; computed per view, then averaged; fp32, outside autocast. Directions depend only on (seed, step), so they are identical across arms | LeJEPA's minimal implementation |
| 3 | Prediction term | LeJEPA form: mean squared distance of the two view embeddings to their mean. Arm A weights each pair (1.0 or 0.3) and normalizes by the sum of weights, so the term has the same scale in every arm | Keeps λ meaning the same in A, B, C |
| 4 | Where the loss acts | On the mean-pooled encoder output itself: no projector, no predictor head. Metrics use the same embedding | §4.3 says no predictor; simplest |
| 5 | Optimizer | AdamW, lr 5e-4, betas (0.9, 0.999), weight decay 0.05 (none on biases, LayerNorm, embeddings), gradient clip 1.0 | LeJEPA-like defaults, not tuned |
| 6 | Schedule | Linear warm-up over 10 % of the steps, then cosine to 0. Defined as a fraction, so it scales if A2 reduces the steps | Simplest |
| 7 | Arm A sampling of 0.3 neighbours | Anchor uniform over train renderings. With probability 0.5 the positive is a uniform rendering of a uniform *other* class of the same family instance (loss weight 0.3). Otherwise it is another rendering of the same class (weight 1.0) | Half the batch stays on verified equivalences. Drawing edges in proportion to weight would make ~87 % of pairs family pairs |
| 8 | Arm B corruption | Each of the two views is corrupted independently. Spans of 4 tokens cover about 15 % of the rendering; with probability 0.5 they are replaced by a `[MASK]` id, otherwise deleted | BERT-like rate; "masked/dropped spans" of §4.3 |
| 9 | Batch 128 | 128 **sequences** = 64 pairs × 2 views. The amendment's 15 min/run estimate counts 128 sequences of 512 tokens | Matches A2's arithmetic |
| 10 | Equal tokens | Steps and batch are equal across arms. Arms are not token-equal: B's deleted spans are shorter. Real (non-pad) tokens per run are recorded in the receipt. Measured over 200 steps: about 25.8k (A), 24.2k (B), 24.9k (C) real tokens per step | §4.3 "fixed total tokens" cannot hold exactly with equal steps; reported, not forced |
| 11 | Vocabulary / size | Qwen2.5-Coder ids seen in **train** are remapped to a compact table, plus PAD/UNK/MASK; val/test ids not seen in train map to UNK (measured rate: 0). The corpus uses only 115 distinct ids, so the encoder (4 layers, hidden 512, 8 heads, FFN 2048, pre-LN, GELU, learned positions, dropout 0.1, mean pooling) has **12.9M parameters, not "about 30M"**. The full 151k-id table would add 78M parameters that the corpus never touches. BERT-small's ~29M is about 12.6M of Transformer layers plus about 15.6M for a 30,522-token embedding table; the 12.6M non-embedding count here matches it | The amendment fixes 4 layers × 512; the count follows from that. **Owner: accept 12.9M (same layers as BERT-small, smaller table), or ask for a different width?** |
| 12 | Init | `torch.manual_seed(seed)` immediately before the model is built, normal(0, 0.02) weights. The init hash is checked to be equal across arms for each seed | "identical initialization seed per arm" |
| 13 | Checkpoint selection | Candidates at 25/50/75/100 % of the steps. After all 9 runs, validation R@1 is scored once on every candidate; the best wins (ties go to the later step). A freeze hash is written, then test is scored once. A second test scoring is refused | §4.4: validation is the only data that selects anything, and it is scored once |
| 14 | R@1 with ~19 renderings per class | Each test rendering queries all other test renderings by cosine. A hit means the top-1 result is of the same class. Hits are averaged inside each class, and the class is the bootstrap unit. R@5 and MRR are defined the same way (rank of the first same-class item) | §4.5 says "the other rendering"; classes have many |
| 15 | H3 | Procrustes is fitted on the L2-normalized qasm → python embeddings of 4,096 train circuits (a fixed subsample). Each test qasm rendering, rotated, queries all test python renderings. `h3_circuit` (reported as H3) counts a hit when the top-1 is the python text of the **same circuit**; `h3_class` (same class) is also reported | "two renderings of the same circuit" |
| 16 | Nuisance probe | Two multinomial linear probes (full-batch Adam, 300 iterations, on standardized embeddings), trained on the same 8,192 train renderings and scored on test. Labels: gate set, taken from `prov` (ibm / u_cz / rot_cx / native); formatting style, parsed from the text (qasm: register name, separator, joiner; python: variable name). Majority baselines are reported | Style is not stored by X3-1 |
| 17 | RankMe | Garrido et al. on the test embeddings, mean over seeds; G3 compares arm A with arm B | |
| 18 | A2 projection | Projected total = 9 × (steps × measured s/step + evaluation time per run). Evaluation time = (val × 4 candidates + test + 8,192 train renderings) × measured encode s/sequence. The 50 probe steps are timed whole, including the first (conservative). Steps start at 1,500 and never go above it | The 3.0 h is the total T4 budget, so evaluation counts |
| 19 | §4.6 vs §5 | Mixed per-seed signs downgrade to INCONCLUSIVE only when G1 and G2 hold (§5 table). If G1 or G2 fails, the verdict is NOT_MET | §5's verdict rules are the fixed ones |
| 20 | Run aborts | A VRAM shortfall, a lost lease, or a checkpoint changed after the freeze stops the run as `ABORTED` (exit 3, resumable, not a verdict). Nothing is written to `artifacts/experiments` in that case | An environment failure is not NOT RUN |

## Guards (not choices, listed for review)

- fp16 autocast with GradScaler and fp32 master weights; never bf16.
- The lease `hivemind-e17-x32` is held for the whole run (probe, 9 trainings, val, test), with a heartbeat every 300 s (TTL 1800 s).
- `torch.cuda.mem_get_info` is checked at start and every 25 steps, and the run aborts below 4,300 MiB free. The allocator is
  capped at free − 4,300 − 512 MiB.
- `--grad-checkpoint` (activation recompute, same gradients, tested) is available if the allocator cap is too small.
- Resumable: a full checkpoint (model, optimizer, scheduler, scaler, RNG states) every 100 steps; the batch of a step depends only on (arm, seed, step).
  A test checks that an interrupted and resumed CPU run is bit-identical to a straight one.
- A CUDA out-of-memory error stops the run as `ABORTED` and says to relaunch with `--grad-checkpoint`. The probe is recorded
  once: if the flag changed after it, the receipt notes it and the step count stays the one recorded.
- `--smoke`: CPU, 2-layer 64-wide encoder, about 270 items, all from the **train** split. A few train family instances are
  relabelled as pseudo-val and pseudo-test, so the real val and test splits are never encoded in smoke. It runs 40 steps and
  every phase including bootstrap and verdict. Output
  goes to `<out>/smoke/` only and is labelled `SMOKE, not a result`, with verdicts prefixed `SMOKE_`.
