# JEPA-X² near-miss DPO v3: honest recipe sweep (pre-registration), 21 Dec 2026

Written **before any v3 run** (no GPU job of this protocol has started when this file is committed). All thresholds are **proposals for the owner**; the owner may amend them before the first run, and any amendment after the first run voids the affected domain's result.

## Why a v3

- v1 (20 Dec, one seed) gave +0.14 to +0.23 AUROC over base. v2 on the corrected, length-balanced `candidates_v2` (PR #1233) gave Quantum **+0.107 [0.019, 0.198]** over base but **below the length-only score (0.631)**, and Bio **+0.006**. Both v2 verdicts were `NOT_MET`.
- The v2 receipts end at `pref_acc = 1.0` after 400 steps (909 / 624 pairs): the training set is memorised. v2 used one hand-picked recipe (norm_dpo, beta 2.0, lr 5e-5, label smoothing 0.05, 400 steps), so the question "is there a better recipe?" is open, and answering it by trying recipes **on the held-out set** would be tuning on the test.
- v3 therefore selects **only on an inner validation split of the training clusters** and touches the wave-2 held-out set **once per domain**, for the selected configuration.

## Data (facts computed on CPU by `scripts/dpo_v3_sweep.py plan`, frozen here)

| | Quantum | Bio | Rust/Verus |
|---|---|---|---|
| Training candidates `candidates_v2/*_train_candidates.jsonl` | 1,116 (58 clusters, 685 + 224 pairs) | 759 (42 clusters, 426 + 198 pairs) | **absent** (no `candidates_v2` file; only the wave-2 held-out file exists) |
| Inner split (seed 20261221, cluster-level) | train 44 clusters / 685 pairs, **val 14 clusters / 224 pairs / 210 unique items** (fraction 0.25) | train 29 clusters / 426 pairs, **val 13 clusters / 198 pairs / 165 unique items** (fraction 0.30, so val ≥ 12 clusters; 0.25 would give 10) | not run |
| Wave-2 held-out `wave2_heldout_candidates/*.json` | 270 candidates, 32 mixed clusters | 330 candidates, 32 mixed clusters | 228 candidates, **not used** |
| Cluster overlap train/held-out, val/held-out | 0 / 0 (proved by `plan`) | 0 / 0 | n/a |
| Length-only AUROC (oriented at the better direction, gate convention), train items | 0.534 (shorter is valid) | 0.580 (shorter is valid) | n/a |
| Length-only AUROC, inner val | 0.535 (shorter) | 0.507 (shorter) | n/a |
| Length-only AUROC, wave-2 held-out | **0.629** (longer is valid) | 0.501 (longer) | n/a |
| Length-matched (≤ 10 %) subset of held-out | 142 items, 31 clusters | 194 items, 29 clusters | n/a |
| Train pairs surviving the ≤ 10 % length-match filter | 644 / 685 (94 %) | 407 / 426 (96 %) | n/a |

Facts the owner should see:

1. **Rust/Verus is excluded**: there is no v2 training file. Adding it needs a `build_jepa_x2_candidates_v2.py` run for rust first; the sweep refuses the domain with `SKIPPED_NO_TRAIN_DATA`.
2. The v2 receipts' "46 / 42 clusters" counted the 14 / 10 validation clusters plus the 32 wave-2 clusters. The wave-2 set alone has **32 mixed clusters**, and 31 / 29 in the length-matched subset, so the proposed "≥ 23 clusters" rule is reachable.
3. **The wave-2 Quantum set has a length confound that the training data does not** (length-only 0.629 with "longer is valid", against 0.534 with "shorter is valid" on train and inner val). A model that learned the training length direction would be anti-correlated on the held-out set; that is the length-only trap the gate is built to expose. Inner-validation selection cannot see this confound; the held-out gate (vs length-only and length-matched) can.
4. Length-matched **pairing** keeps 94–96 % of the pairs, so it is nearly a no-op on these data; it is implemented (`--pairing matched`) and tested but **not in the grid** (spending 4 of 8 runs on a near-identity is a poor use of T4 hours).
5. The inner validation sets are small and **positive-poor**: Quantum 14 clusters, 210 unique items of which only **20 are verified**; Bio 13 clusters, 165 items, **35 verified** (pairs reuse the same chosen code; unique positives are few). The inner AUROC has a standard error of roughly 0.05–0.07, below the gate's own 24-per-class floor, so the inner margin is a coarse filter, selection among 8 configurations has a winner's curse, and the kill rule "margin ≤ 0" is weak (it only stops a configuration that is no better than length). The owner may want a stricter proposal such as margin ≥ 0.05; it is **not** adopted here, because the brief fixes ≤ 0. The held-out step, not the inner margin, is the evidence.

## Grid (identical for each domain, 8 configurations = one training run each)

Fixed for all runs: backbone Qwen2.5-Coder-7B-Instruct NF4, LoRA r16/α32 on q,v,o, `--mode norm_dpo` (as v2), gamma 0.25, `--max-len 512`, `--max-pairs-per-cluster 16`, `--grad-checkpoint`, one pair per step, constant lr, no scheduler, pairing `all`.

Full factorial 2 × 2 × 2 (configuration ids `c1..c8` in this order, beta slowest, label smoothing fastest):

| id | beta | lr | label smoothing |
|---|---|---|---|
| c1 | 0.5 | 2e-5 | 0.05 |
| c2 | 0.5 | 2e-5 | 0.20 |
| c3 | 0.5 | 5e-5 | 0.05 |
| c4 | 0.5 | 5e-5 | 0.20 |
| c5 | 2.0 | 2e-5 | 0.05 |
| c6 | 2.0 | 2e-5 | 0.20 |
| c7 | 2.0 | 5e-5 | 0.05 |
| c8 | 2.0 | 5e-5 | 0.20 |

(c7 is the v2 recipe.) **Steps** are the early-stopping axis, not extra runs: each run trains up to 400 steps and scores the inner validation set at steps **{100, 200, 400}**. Because lr is constant and the trainer's pair sampler is seeded, the 100- and 200-step states are exact prefixes of the 400-step run (up to CUDA non-determinism), so the three step values cost one run. The adapter of the best inner-validation step is saved. Early stop: the run ends at a checkpoint where inner-val AUROC is more than 0.02 below the best so far.

## Inner split and seeds

- Split: `split_clusters_disjoint` on the within-cluster preference pairs of `candidates_v2`, **split seed 20261221**, val fraction 0.25 (Quantum) / 0.30 (Bio), minimum 12 val clusters. The split happens **before** any pair filtering, so every configuration has the same validation items (asserted by comparing `items_sha256` of all receipts and the one in the plan).
- Cluster-disjoint from the wave-2 held-out clusters: asserted by `plan` and again before any held-out scoring.
- Training seeds: seed 1 = 20261221 (selection run), seed 2 = 20261222, seed 3 = 20261223 (each also seeds torch, hence the LoRA initialisation). The **split seed never changes**.
- Inner validation never enters an adapter registry; v3 does not register adapters. Registration for deployment is a separate owner step.

## Selection rule (inner validation only)

For each configuration: `margin = AUROC(adapter, best step) − AUROC(length-only, inner val)`, the length-only score oriented at its better direction on the same items (the hardest control, as in the gate). Because the inner set is the same for all configurations, ranking by margin is the same as ranking by inner AUROC; the length-only score matters only for the kill rule. Select the configuration with the **largest margin; ties (equal to 6 decimals) are broken by the smaller selected step, then by the smaller config id**. Selection needs all 8 configurations finished (or skipped for a recorded reason); it is written once to `selection.json` with a SHA-256 and cannot be rewritten. The held-out set plays no part.

## Kill criterion

If the best margin is **≤ 0** (no configuration beats the length-only score on the inner validation), the domain is recorded `NOT_MET (killed on inner validation)`; **no replication, no held-out scoring, no further tuning**. Report and stop.

## Replication, then one held-out step

1. Re-train the selected configuration with seeds 2 and 3 for exactly the selected step count (no re-selection), **before any held-out access**.
2. Score the three adapters (seeds 1, 2, 3) on the wave-2 held-out set in **one** held-out step per domain. Each (domain, seed) is protected by an `O_EXCL` marker file; a second attempt is refused, as is a held-out step before `selection.json` exists, for a non-selected configuration, or after a kill.

## Success gate (held-out, per seed; proposal)

A seed is `MET` iff all of:

- ≥ **23** mixed clusters in the held-out set and ≥ 23 in its length-matched subset (32 / 31 and 32 / 29 available);
- paired cluster-bootstrap Δ AUROC (adapter − base) **CI lower bound > 0**;
- Δ AUROC (adapter − length-only score) **CI lower bound > 0**;
- the length-matched (≤ 10 %) subset's Δ AUROC (adapter − base) **CI lower bound > 0** (stricter than the existing gate, which checks the point value);
- the gate's size floors (N ≥ 48, ≥ 24 per class).

The domain is `MET` iff seed 1 is `MET` **and** seeds 2 and 3 each have point Δ over base > 0, point Δ over length-only > 0 and point length-matched Δ > 0 (same sign on all three; their CIs are reported, not required). Otherwise `NOT_MET`. The v3 verdict is computed in the sweep from the report fields; `heldout_adapter_gate.MIN_CLUSTERS` is not changed. **A `MET` is evidence about ranking, not a promotion**: the pass-rate regression check of 18 Dec (Bio −11.9, Quantum −8.7 points) is a separate precondition for any use.

## Kill and stop rules (operational)

- Any configuration whose run fails keeps status `FAILED` with its error; failed runs are not retried silently (the owner decides), and selection refuses an incomplete grid.
- Hard stop time argument `--stop-at` (UTC): a configuration whose estimated duration does not fit is not started; the trainer receives `--max-gpu-seconds` = time left. The sweep is resumable; each configuration receipt is sealed with its SHA-256 and re-verified on resume.
- ≥ 4,300 MiB free VRAM at all times (shared GPU lease `scripts/t4_gpu_lease.py`, which also kills the job if the floor is breached); the sweep never unloads, stops or evicts any Ollama model, and waits or exits 75 instead.
- Not in scope: `/opt/hivemind/t4/`, `ROADMAP.md`, workflows, `third_party/`, other pre-registrations.

## Estimated T4 time (measured: Quantum 3.6 s/step, Bio 2.5 s/step, 0.345 s per scored item for adapter + base, from the v2 receipts)

| | Quantum | Bio |
|---|---|---|
| One configuration: load ~2 min + 400 steps + base and 3 inner scorings (~1 min each) | ≈ 28 min (worst case, no early stop) | ≈ 21 min |
| 8 configurations | **≤ 3.8 h** | **≤ 2.8 h** |
| Replication, 2 runs at the selected step (≤ 400) | ≤ 0.9 h | ≤ 0.7 h |
| One held-out step (3 adapters × (load + score)) | ≈ 0.2 h | ≈ 0.2 h |
| **Total per domain** | **≤ 4.9 h** | **≤ 3.7 h** |

Both domains: **≤ 8.6 h worst case, about 6–7 h expected** with early stopping. This exceeds the "15–20 min per configuration" in the brief (the measured 400-step cost is 17–24 min before loading and scoring); a 200-step cap would cut about 40 %, at the price of dropping the 400-step arm.
