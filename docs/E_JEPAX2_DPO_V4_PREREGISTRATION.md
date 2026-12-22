# JEPA-X² near-miss DPO v4 on length-neutral data (pre-registration DRAFT), 22 Dec 2026

**Status: DRAFT.** This file registers nothing until the owner merges it. The owner may change any threshold before merge.
After the first v4 GPU job starts, any change voids the affected domain's result.

No v4 run has been made. Writing this file used no GPU, no model inference and no adapter evaluation. The data step
(`scripts/build_jepa_x2_candidates_v3.py`) is CPU only.

**Status note, 22 Dec 2026 (runner written, CPU-tested only; no rule changed).** The §4 step 5 runner now exists:
`scripts/dpo_v4_run.py`, with tests in `tests/test_dpo_v4_run.py`. It needs review before any GPU job.

- **What it does.** It checks the SHA-256 of all four `candidates_v3` files per domain against the manifest. It
  reproduces the §2 split from `<d>_trainval_candidates.jsonl` and checks the cluster ids against the manifest, in the
  real and the `--dry-run` trainer path:
  - Quantum: 23 / 16 clusters, 368 / 249 pairs;
  - Bio: 20 / 12 clusters, 306 / 168 pairs.

  It then trains c1 with seeds 20261223–25 and claims the three held-out markers only after all three seeds are DONE
  (§4 step 2). Finally it applies the §5 table: margin +0.01, size floors 48 / 36 mixed clusters.
- **What was run.** Only CPU tests and a `--dry-run` on the frozen data: a stub trainer and a hash scorer, passed
  through the real `evaluate_heldout`. No GPU, no model, no lease, no Ollama call.
- **Still open.** The first real job must calibrate `--need-mib`; the default is the v3 value of 7,000 MiB.

## 1. Why a v4

v3 (`docs/JEPA_X2_DPO_V3_RESULTS_2026-12-22.md`) ended `NOT_MET` in both domains. Those verdicts stand and are not
relabelled here.

In Quantum the adapter lost to "prefer the longer answer": length-only scored 0.629 on the wave-2 held-out set. On
training data length pointed the other way (0.534, "shorter is valid"). In Bio the comparison with length-only had a
CI that touched 0 (32 clusters).

At equal length, the adapter beat the base model in both domains. LL-2026-12c §3 draws the rule: fix the data, not the
recipe. v4 is one fixed recipe on new data where length predicts nothing.

## 2. Data: `candidates_v3` (frozen, CPU, deterministic)

**Where the data is.** The files are in `/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/candidates_v3/`, not in
git, and they do not overwrite `candidates_v2`. The manifest is committed as
`artifacts/experiments/E_JEPAX2_CANDIDATES_V3_2026-12-22.json`; it holds the SHA-256 of every file. Building twice
gives the same bytes, including under another `PYTHONHASHSEED`; a test checks this.

**Inputs.** The build uses only existing local files: `candidates_v2/<d>_train_candidates.jsonl` and
`wave2_heldout_candidates/<d>.json`. It downloads nothing, generates nothing with a model and runs no oracle. Every label
is the oracle label already recorded in those files.

### How the files are built

1. **Placeholder filter.** The trainer's GWAYA Stage-0 filter runs first, so all counts below are the trainer's
   counts.
2. **Length window per cluster.** Each cluster keeps `k` positives and `k` negatives whose lengths all fall inside one
   window: the shortest is at least 0.9 × the longest. So every within-cluster pair the trainer can form differs by at
   most 10 %.
   - `k` is at most 4 in train and inner-val. Then `k × k ≤ 16`, the trainer's pair cap, so every kept candidate
     appears in some pair. In v3 only 20 / 35 inner-val positives were ever seen, because of this cap.
   - `k` is at most 8 in the held-out set.
   - Each cluster has equal class counts, so the length terms between clusters cancel. Within a cluster the subset is
     chosen to keep the split's running Mann-Whitney balance near ½.
   - Clusters with no such window are dropped: 3 in Quantum, 6 in Bio. The manifest lists them.
3. **Leakage groups.** Two clusters are linked if they share any of: a function name, an exact candidate string, a
   prompt with char-5-gram Jaccard ≥ 0.70, or a reference/wrong code with Jaccard ≥ 0.70 (the v2 thresholds).
   - A linked group always goes to one split.
   - The only links found are inside wave-2 (for example `qb2_val_rx_gate` and `qb2_val_ry_gate`). Wave-2 is all held
     out, so these links stay on the held-out side.
4. **Allocation rule.** This rule was fixed in the builder before any length-only AUROC was computed.
   - All usable wave-2 clusters are held out. They are evaluation-split tasks of the banks.
   - `candidates_v2` clusters judged by an `exec_harness` oracle move to the held-out set, in seeded hash order (seed
     20261222). Moves stop when the held-out set reaches 48 clusters, or when the train + inner-val pool would fall
     below 20 + 12 clusters.
   - `pinned_io_differential` clusters never go to the held-out set, because their oracle is weaker.
   - The inner validation is the trainer's own `split_clusters_disjoint` with seed 20261222. It takes the smallest
     number of clusters, at least 12, that gives 60 positives, as long as train keeps at least 20 clusters.
5. **The trainer reproduces the split.** Run on `<d>_trainval_candidates.jsonl` with `--split-seed 20261222
   --val-fraction 0.01 --min-val-clusters 16` (Quantum) or `12` (Bio), the trainer gives exactly the inner-val file. The
   builder checks this after writing.
   - The trainer's `--dry-run` ignores `--min-val-clusters` and uses 1. So v4 passes an exact fraction as well:
     `--val-fraction 0.41 --min-val-clusters 16` (Quantum: 39 clusters, round(15.99) = 16) and
     `--val-fraction 0.375 --min-val-clusters 12` (Bio: 32 clusters, 12). These give the same split in dry and real
     runs.
   - Checked on 22 Dec with `train_jepa_x2_nearmiss_dpo_t4.py --dry-run` on CPU:
     - Quantum: 23 train / 16 val clusters, 617 pairs (368 + 249);
     - Bio: 20 / 12 clusters, 474 pairs (306 + 168).

### Numbers (from the manifest)

| | Quantum | Bio |
|---|---|---|
| Train: clusters / items (positives) / trainer pairs | 23 / 184 (92) / 368 | 20 / 156 (78) / 306 |
| Inner val: clusters / items (positives) / pairs | 16 / 126 (**63**) / 249 | 12 / 88 (**44**) / 168 |
| Held-out: clusters / items (positives) | **48** / 346 (173) | **36** / 270 (135) |
| Held-out made of | 31 wave-2 + 17 v2 clusters | 29 wave-2 + 7 v2 clusters |
| Length-only AUROC, oriented (raw): train | 0.502 (0.502) | 0.502 (0.502) |
| Same, inner val | 0.504 (0.504) | 0.502 (0.502) |
| Same, held-out | 0.505 (0.505) | 0.505 (0.505) |
| Length-matched subset of held-out (gate, ≤ 10 %) | 346 items, 48 clusters (all) | 270 items, 36 clusters (all) |
| Train pairs within 10 % | 368 / 368 | 306 / 306 |
| Overlap of cluster ids, raw code, prompts, links (train / val / held-out) | all 0 | all 0 |

**The data-step target is met.** The target band is **[0.40, 0.60]**: on 22 Dec 2026 (about 22:00 UTC) the owner
relaxed it from [0.45, 0.55]. Length-only AUROC (oriented, gate convention) is in the band on every split of both
domains. It also lies inside the old, stricter band.

The raw length direction is the same on train and held-out ("longer is valid" at 0.502 and 0.505), so there is no sign
flip; the manifest records this as `no_sign_flip_train_heldout`. Every length effect is ≤ 0.005.

The data files are unchanged by the band decision. Only the manifest was re-written, with the builder's
`--refresh-manifest` mode, which refuses unless every data file is byte-identical to a fresh build.

**Targets not reached, for the owner to weigh:**

- **Bio held-out has 36 clusters, not 48.** Bio has 68 usable clusters: 29 wave-2, 28 v2 `exec_harness` and 11 v2
  pinned-I/O. Reaching 48 held-out would leave about 20 clusters for training and inner validation together. The
  pre-set floors are 20 + 12, so 36 is the maximum under the rule. With no training floor the maximum is 57.
- **Bio inner validation has 44 positives, not 60.** The train floor (20 clusters) stops it from growing.
- **Training sets are smaller than in v3.**
  - Quantum: 23 clusters and 368 pairs, against 44 and 685 in v3.
  - Bio: 20 clusters and 306 pairs, against 29 and 426.
  - The cause is the 48-cluster held-out set plus the length windows and `k ≤ 4`.
  - With 400 steps at one pair per step, that is about 1.1 epochs (Quantum) and 1.3 epochs (Bio). v3 trained for
    about 0.6 / 0.9 epochs.
- **Ways to get more Bio clusters.** Mine more pinned-I/O tasks, or build oracle candidates for more bank tasks. Both
  need oracle runs on the CPU, which this step did not do.

**Rust/Verus is excluded.** The only local material is the 32 wave-2 held-out clusters. The `rust_dpo_prompted` /
`wave2_rust_nearmiss_dpo` pairs use `verus_test_*` clusters, which are wave-2 clusters themselves. 32 clusters cannot
give both a training side and a 48-cluster held-out set. Adding Rust needs a new Verus-oracle candidate build.

**What changed in the held-out set, and why it is still clean for v4.**

- **Trained-on clusters.**
  - The new held-out set contains the 17 + 7 `candidates_v2` clusters that the v1–v3 adapters trained on.
  - v4 trains new LoRA adapters from the same base model, so no v4 adapter has seen them.
  - No v1–v3 adapter is used in v4.
- **Wave-2 results already seen.** People have read the aggregate held-out results of the 31 + 29 wave-2 clusters (v2
  and v3 reports). Nobody tuned anything on them per item. The v4 recipe was chosen without them (§3).
- **Weak channel: v3 inner-validation clusters now in the held-out set.**
  - 4 of the 17 Quantum clusters and 3 of the 7 Bio clusters moved from v2 were in the v3 inner-validation split:
    - Quantum: `q1_qc_cat_lifetime_to_pauli_px_r5`, `q1_qc_underflow_xor_decomposition_r5`,
      `w3_qiskit2_floor_zne_guard_r4`, `w3_rydberg_dressing_non_cm_witness`;
    - Bio: `b1_onco_callens_maurin_kal_py_frailty_log`, `b1_onco_cellmodel_dual_py_shrunk_factor`,
      `bio_train_three_frame_start_count`.
  - The v3 rankings that chose the v4 recipe (§3) were computed partly on these items. That is 4 / 48 and 3 / 36
    held-out clusters, used only through ranks of 8 configurations.
  - This channel is disclosed, not removed. The allocation rule was frozen and the length AUROCs were already seen,
    so re-splitting now would itself be a choice made after looking.
  - The owner may ask for a sensitivity line in the results: the verdict recomputed without these 4 / 3 clusters,
    reported and never gating.

## 3. Recipe (one, chosen from v3 inner-validation evidence only)

**c1: `norm_dpo`, beta 0.5, lr 2e-5, label smoothing 0.05, 400 steps.** The fixed settings are the same as v3:
- Qwen2.5-Coder-7B-Instruct NF4;
- LoRA r16/α32 on q, v, o;
- gamma 0.25, `--max-len 512`, `--max-pairs-per-cluster 16`, `--grad-checkpoint`;
- pairing `all`, one pair per step, constant lr.

**How c1 was chosen.** We took the inner-validation rankings in `E_JEPAX2_DPO_V3_{QUANTUM,BIO}_SELECTION_2026-12-21.json`
and picked the configuration with the lowest mean rank across the two domains:

| Config | Quantum rank | Bio rank | Mean rank |
|---|---|---|---|
| **c1** | 3 | 1 | **2.0** |
| c8 | 1 | 4 | 2.5 |
| c5 | 4 | 2 | 3.0 |
| c4 | 2 | 8 | 5.0 |

- c1's selected step was 400 in both domains, so v4 uses 400.
- No held-out number from v3 (seed-1 deltas, replication seeds) was used.
- The v3 inner validation shares 4 Quantum and 3 Bio clusters with the v4 held-out set (see §2, weak channel).
- The alternative was to keep each domain's own v3 selection: c8 for Quantum, c1 for Bio. It was not taken because
  the brief asks for one recipe.
- On Quantum's inner validation c1 is within 0.016 of c8, which is well inside that set's standard error (≈ 0.05).

There is no sweep and no early stopping in v4. Inner validation is scored and reported, and selects nothing.

## 4. Procedure

1. **Check the data.** Before any GPU job, verify the SHA-256 of the `candidates_v3` files against the committed
   manifest (`tests/test_jepax2_candidates_v3.py::test_frozen_files_match_committed_manifest`).
2. **Train.** Per domain, train seeds 1, 2, 3 with `--torch-seed` and trainer seed 20261223, 20261224, 20261225, on
   `<d>_trainval_candidates.jsonl` with the §2 split arguments. All three seeds finish before any held-out access.
3. **Score the held-out set once.** Score base and adapter for each seed on `<d>_heldout_candidates.json`, using the
   existing `heldout_adapter_gate.evaluate_heldout`: paired cluster bootstrap, 10,000 draws, 95 % CI. Each
   (domain, seed) has an `O_EXCL` marker, and a second attempt is refused.
4. **No changes after the run.** Once a seed is trained, no recipe, data or threshold change. A failed run keeps
   status `FAILED` and is not silently retried; the owner decides.
5. **Runner (not in this PR).** `scripts/dpo_v3_sweep.py` points at `candidates_v2` and `wave2_heldout_candidates` and
   runs a grid. v4 needs a small runner, or a `--data v3` mode, that runs this fixed recipe under the shared T4 lease.
   It must be reviewed before any GPU job.

## 5. Success criterion (per domain)

Definitions, all computed on the held-out set:
- **Δ_base** = AUROC(adapter) − AUROC(base model).
- **Δ_len** = AUROC(adapter) − AUROC(length-only, oriented). On these data length-only ≈ 0.505.
- **Best simple baseline** = the larger of AUROC(base) and AUROC(length-only).

| Verdict | Rule |
|---|---|
| **MET** | Seed 1: the CI lower bound of Δ_base is > 0, the CI lower bound of Δ_len is > 0, and the point gain over the best simple baseline is ≥ +0.01. Seeds 2 and 3: point gain over the best simple baseline > 0 (same sign). |
| **NOT_MET** | All three seeds scored, size floors met, and the MET rule fails. |
| **INCONCLUSIVE** | A seed has no held-out receipt (failed run, stop time), or the gate's size floors fail: N ≥ 48, ≥ 24 per class, and mixed clusters ≥ the frozen count (48 Quantum, 36 Bio). |

- **Always reported, never gating:**
  - the length-matched subset (on these data it is the whole held-out set);
  - inner-validation AUROC;
  - training `pref_acc`;
  - the CIs for seeds 2 and 3.
- The two domains are decided separately. `heldout_adapter_gate.MIN_CLUSTERS` is not changed.
- The +0.01 margin was chosen by the owner on 22 Dec 2026 ("oui, même 0,01"; modest margin, CI lower bound > 0 kept). BILAN §4 had
  proposed +0.03 and the first draft +0.02. The owner also accepted 36 held-out clusters for bio (target 48 not reachable with local data).

## 6. Cost (from v3 receipts)

| | Quantum | Bio |
|---|---|---|
| One 400-step c1 run, measured in v3 (load, training, inner scorings) | 1,883 s (seed 1) | 1,043–1,181 s (3 seeds) |
| 3 seeds | ≈ 1.6 h | ≈ 1.0 h |
| Held-out step: 3 × (load ≈ 2 min + items × 0.345 s) | ≈ 0.2 h (346 items) | ≈ 0.2 h (270 items) |
| **Total, +25 % margin** | **≈ 2.2 h** | **≈ 1.5 h** |

- Both domains together: about **3.7 h of T4** with margin.
- Inner validation is smaller than in v3, so scoring is a little cheaper.
- Guards are the same as in v3:
  - ≥ 4,300 MiB free VRAM under `scripts/t4_gpu_lease.py`;
  - no Ollama model is unloaded or evicted;
  - nothing is written under `/opt/hivemind/t4/`;
  - no adapter is registered.

## 7. What a pass would and would not mean

**A MET would mean:**
- on new task clusters where length carries no signal (length-only ≈ 0.50), the DPO adapter ranks oracle-valid
  candidates above near-misses better than the base model;
- the gain is large enough that the 95 % cluster-bootstrap CI excludes 0 for seed 1, and all three seeds point the
  same way.

**A MET would not mean:**
- **Not a deployment.** No adapter is registered or promoted. The pass-rate regression check of 18 Dec (Bio −11.9,
  Quantum −8.7 points) is still a separate precondition.
- **Not a claim about the full system.** It says nothing about GWAYA end-to-end, about false-VERIFIED rates, or about
  domains other than Quantum and Bio. Rust/Verus is not tested.
- **Not evidence that a v1–v3 adapter was right.** Their `NOT_MET` verdicts stand.
- **Not independence of the clusters.** Clusters are tasks; some are close variants of each other (cat-qubit tasks,
  Bell states). The CI resamples clusters, not task families.
- **Limited evidence in Bio.** Bio's held-out set has 36 clusters, so its CI is wider than Quantum's. A Bio pass is
  weaker evidence than a Quantum pass of the same size.

**A NOT_MET would not mean:**
- **Not "DPO cannot learn validity."** It would be one recipe on small training sets (20–23 clusters). It would mean
  that this recipe, on this data, does not beat the best simple baseline by the registered margin.
