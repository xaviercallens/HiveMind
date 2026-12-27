# PREREG — micro-slot 4 (HiveMind PR #1304 @ `79158fd0`, `t4_job: biolm`)

Frozen 2026-12-27 before any run of this probe. Nothing below may change after the first non-dry run; a later change
means a new prereg file and a new receipt.

## 0. What the PR contract asks and what this slot can actually decide

`artifacts/experiments/PREREG_T4_MICRO_SLOT4_BIOLM_2026-12-26.json` (file sha256
`b7886466a83bf2eb711240a7e5403fcd8b18e9665f0cf13881ca4819c7dda6ee`, `config_sha256` verified to recompute from its body)
asks for: *"Verify BioLM DPO v4 regression anchor + JEPA-DNA deterministic VICReg & 2-stage freeze (V2) on real Tesla T4
CUDA"*, with gates `backend_must_be: cuda_t4`, `peak_cuda_allocated_mib_gt: 0`, `rankme_h_gt: 20.0`,
`p0_annihilation_norm_lt: 1e-06`, `min_free_vram_mib_observed_ge: 4300`.

**This slot does not measure the checkpoint the contract's words point at, and says so.** "BioLM DPO v4" is the run in
`dpo_v4_20261223/bio/` (2026-12-23): a **7B PEFT adapter** (`seed{1,2,3}/jepa_bio_norm_dpo_7b_adapter/adapter_model.safetensors`,
33 MB each) with a sealed `final.json`. Loading a 7B NF4 backbone took **`496.5 s`** in micro-slot 3, so one load plus
two arms plus a PEFT adapter does not fit 15 minutes. This slot measures **`jepa_biolm_15b_p0.pt`** (1.5B,
2026-12-03) instead — **a different checkpoint from the one the objective names**. Any reader must not take a result
here as a result about DPO v4. A real DPO-v4 regression check needs its own 25-30 minute slot.

**Not decidable in a 15-minute slot, and therefore NOT attempted here:**
- *JEPA-DNA deterministic `VICReg` + 2-stage `freeze_encoder_steps` (V2)*. Both are **training-time** changes: deciding
  whether they help needs at least one training run per arm under a `1.92x-3.98x` training-VRAM overhead. 15 minutes
  buys no training. This slot measures the **already-trained** BioLM `P_0` adapter instead.
- *`||ΔW V_0^T||_F < 1e-6`*. Checked: `jepa_biolm_15b_p0.pt` stores only
  `adapt_layers, adapter_tag, backbone, domain, lora_alpha, lora_rank, lora_state_dict, scale, schema` — **no `V_0`, and
  no calibration recipe**. A freshly calibrated `V_0` could therefore not be shown to be the one this adapter was
  projected against (micro-slot 2 could only check `v0_matches_run5_per_module` because Run 5's calibration was
  reproducible), and an annihilation norm measured against a *different* `V_0` tests nothing. Reported as
  **NOT MEASURED**, with the reason, exactly as micro-slot 3 did for the quantum checkpoint.
- The 7B NF4 variant (`jepa_biolm_7b_nf4_p0.pt`). Micro-slot 3 measured the 7B NF4 load alone at **`496.5 s`** of a
  `687.5 s` wall; two arms on top do not fit. A 7B version of this probe needs a 25-minute slot.

**`rankme_h > 20` is reported but is not used as a pass bar, because it cannot fail.** On a real backbone, measured on
2026-12-27 in micro-slot 2 on the same machine, the **untrained base** (adapter modules inactive) scored RankMe
`84.510` (evaluator formula) and `63.362` (M4.2 formula) against `110.253` / `82.061` for the adapter — both arms clear
`20` by more than a factor of three. This slot therefore registers a **contrast** bar instead (§3).

## 1. Fixed inputs

| input | value |
| :--- | :--- |
| PR head (pinned; the probe refuses any other) | `79158fd03b157af6034888d5d0355bd9bfa30e2d` |
| backbone | `Qwen/Qwen2.5-Coder-1.5B-Instruct`, fp16, local snapshot only (`HF_HUB_OFFLINE=1`) |
| adapter | `jepa_biolm_15b_p0.pt`, sha256 `33e05a99d86f51abfa6f8ecf9af76c20943c5764fd2f2a063e7544c93a0dab79` |
| adapter shape | 36 `ThinProjectedLoRALinear` modules, layers 16-27, `o_proj`/`gate_proj`/`up_proj`, rank 32, alpha 64 (scale 2.0) |
| `V_0` | **not set** — the saved `lora_A` is used as saved, as micro-slot 3 does for the quantum checkpoint |
| evaluation splits | `candidates_v3` domain `bio`: `bio_train_candidates.jsonl` (156 items, 20 clusters, 78/78) and `bio_val_candidates.jsonl` (88 items, 12 clusters, 44/44), each sha256-checked against `candidates_v3/manifest.json` |
| never opened | `bio_heldout_candidates.json` (270 items) — the **spent** held-out split |
| scorer | `completion_mean_logp` (mean per-token log-prob of the candidate code given the task prompt), `max_len = 512`, `refuse_truncation=True` — the longest item measures 283 tokens, so nothing is truncated |
| RankMe inputs | the first 128 unique `(cluster, code)` items of the train split in sorted order, `L = 256`, `enc_bs = 4` |
| label shuffle seed | `20261227` (frozen) |
| bootstrap | `paired_delta_auroc_ci`, cluster-aware, 10,000 resamples, as the repository's own `evaluate_heldout` uses |

## 2. What the splits have been used for, and what the numbers therefore do and do not mean

Traced from file dates and the DPO runs' own receipts, not assumed:

| fact | evidence |
| :--- | :--- |
| the adapter under test **predates** these splits by 19 days | `jepa_biolm_15b_p0.pt` 2026-12-03; `candidates_v3/*` 2026-12-22, `split_seed 20261222` |
| so these 244 items are **unseen by this adapter** | it could not have been trained on files that did not exist |
| but they are **not fresh for the bio programme** | the manifest records `trainer_pairs` of 306 (train) and 168 (inner-val) preference pairs, which fed the later DPO runs |
| and the inner-val split **selected** the DPO v4 checkpoint | `dpo_v4_20261223/bio/final.json` -> `inner_val_non_gating.seed1`: `n_items 88`, `n_clusters 12`, `base_auroc 0.5517`, `selected_auroc 0.6777` at `selected_step 400` |
| the held-out split is **spent** | the same file records `heldout_accessed: true` with three sealed `heldout_receipts` |

So an AUROC here is a genuine **out-of-sample measurement for this 1.5B adapter**, and it is **not** a fresh evaluation
of the bio programme: the same items have already shaped a later model's pairs and its checkpoint choice. The receipt
says both. `bio_heldout_candidates.json` is never opened. A fresh, never-scored, oracle-labelled bio set does not exist
on this host; building one is named as missing work in the report, not faked here.

DPO v4's `base_auroc 0.5517` / `selected 0.6777` are **not** a comparison value for this slot: they are a 7B PEFT model
on a different `items_sha256` (`933f1696…` against this probe's `a9e45f1f…`, different row encodings). Quoting them
beside a 1.5B number would be the kind of cross-design comparison this review lineage keeps objecting to.

## 3. Registered measures, bars and controls

Every run reports two arms on **the same inputs in the same session**: `ADAPTER` (modules active) and `BASE` (the same
weights with every module inactive — the untrained-adapter control).

| # | measure | registered bar | can it fail? |
| :--- | :--- | :--- | :--- |
| M1 | AUROC of the adapter minus AUROC of the base, cluster-aware paired bootstrap | `ci_low > 0` on the train split | yes — a dead or mis-loaded adapter gives `ci_low <= 0` |
| M2 | AUROC of the adapter minus the **length-only** control, oriented at its better direction | `ci_low > 0` | yes — this is how a length artefact is caught |
| M3 | length-matched 1:1 within-cluster subset (tolerance 0.10), adapter minus base | `delta_auroc > 0` | yes |
| M4 | **shuffled-label plumbing check**: the same adapter scores with labels permuted (seed `20261227`) | AUROC in `[0.35, 0.65]` | only for a gross wiring fault. At 78/78 the SE is about `0.046`, so the band is over `3 sigma` wide and no realistic scorer defect would trip it. It is a plumbing check, not the fake-pass control — **the BASE arm (M1) is the fake-pass control.** |
| M5 | dead-dimension fraction (M4.2 formula) | adapter `<= 15 %` **and** base `> 15 %` | yes — this is the contrast bar that replaces `rankme_h > 20` |
| M6 | `RankMe` contrast | `RankMe(adapter) - RankMe(base) >= +5` on both formulas | yes |
| M7 | device really used | `cuda_active` from measurement (nvidia-smi delta `>= 200 MiB` **and** torch params on `cuda` with `max_memory_allocated > 0`) | yes |
| M8 | VRAM floor | minimum sampled free VRAM `>= 4,300 MiB` throughout | yes — the probe aborts and seals an ABORTED receipt |
| M9 | wall | `<= 900 s`, internal budget `840 s`, `SIGALRM` at `880 s` | yes |

`rankme_h > 20` and `peak_cuda_allocated_mib > 0` from the PR contract are reported next to M5/M6/M7 and explicitly
labelled **non-discriminating** (the first is cleared by the untrained base, the second by any CUDA allocation at all).

## 4. Kill criteria (the run is reported as KILLED, not as a result)

1. No CUDA evidence (silent CPU fallback).
2. Free VRAM below `4,300 MiB` at any 1 s sample.
3. Wall above `900 s`.
4. Fewer than 36 of the 36 adapter modules loaded.
5. M4 outside `[0.35, 0.65]`.

## 5. Refusals before any GPU work (exit 75 retry, exit 4 needs a human)

`~/ops/PAUSE` present; outside 07:00-16:00 UTC or less than 16 min before 16:00; shared GPU lease held; HiveMind
`t4_gpu.lock` held; any Ollama model resident (this probe loads none); free VRAM below `4,300 + 4,500 MiB`; the PR head
moved; the checkout dirty; the contract's `config_sha256` not matching its body; the adapter sha256 different; any split
file sha256 different from the manifest.
