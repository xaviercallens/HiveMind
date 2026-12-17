<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# Agora Hermes (`socreateai-agora-hermes-node1`) — Tiered Tesla T4 Campaign (2026-12-17)

> **Target Host:** `socreateai-agora-hermes-node1` (GCP Spot NVIDIA Tesla T4, `15,360 MiB` VRAM, `us-east4-b`)  
> **Companion PRs (zero file overlap):** PR `#1176` (**GWAYA × JEPA-X²** fail-closed bridge) · PR `#1177` (**Run 4** order-sensitive pooling + AUROC diagnostics + CPU honest-AUROC scorer)  
> **Owner Directive (`2026-12-17`):** Improve JEPA-X² & GWAYA on the T4 with **more training, more data, better models, and GWAYA integration**, using realistic, step-by-step targets: **~60% (complex) → ~80% (standard) → > 90% (well-improved)**.  
> **Honesty Rule:** Every baseline below is read directly from a committed receipt. Any gate not met is reported honestly as `NOT MET` (`HOLD_REJECT_REGRESSION`) — never promoted and never adjusted post-hoc.

---

## 1. AUROC Diagnostic Summary (Why Run 3 Plateaued & How We Fix It)

Source receipt (PR `#1177`): `artifacts/experiments/JEPA_X_AUROC_DIAGNOSTIC_ANALYSIS_2026-12-17.json`.

| Bottleneck | Exact Evidence from Committed Receipts | Concrete Fix in This Campaign |
| :--- | :--- | :--- |
| **B1. Mean-pool order blindness** | Run 3 `tactic_reverse` = `0.4821` (ctrl) / `0.4931` (trt) on 192 unseen traps (`masked_mean_pool` is permutation-invariant). Macro 3-family mean = `0.5995`; lifting `tactic_reverse` alone to `0.75–0.80` raises macro mean to `0.6888–0.7055`. | **Run 4** (`scripts/run_jepa_leanlm_run4_order_sensitive_t4.py`, PR `#1177`) with `mean_last_hybrid` pooling (preserves exact `(B, d)` shape & `ker(V_0)` compatibility). |
| **B2. Under-trained at 400 steps** | Run 3 control still climbed from `0.6197` (step 200) → `0.6375` (step 400); CVE norm AUROC `0.8573 → 0.8746`. | Increase steps **`400 → 1,000–1,200`** (cosine LR, GradCache `B=16`) and sequence length up to `256–320`. |
| **B3. CVE DPO dilution** | Replacing 100% of Lean hard negatives dropped CVE DPO reward AUROC by **`-0.0403`** (`0.8502 → 0.8099`). | Mix **`--trap-neg-ratio 0.5`** (50% Run 8 negatives + 50% Trap v3 negatives) + add GWAYA-verified non-placeholder DPO pairs. |
| **B4. Missing `N >= 48` AUROC** | Rust, Bio, and Quantum still lack `N >= 48` deduplicated held-out AUROC receipts (old `n=8` retired). | Run `scripts/score_jepa_x2_honest_auroc.py` on CPU (`0 MiB` VRAM) **before** and **after** every GPU stage. |

---

## 2. Step-by-Step Realistic Tiered Targets (`~60% Complex / ~80% Standard / > 90% Mature`)

> **Important methodological note:** Every row separates *discriminative AUROC* (`N >= 48` or `145–192` dedup pairs, 95% bootstrap CI) from *generative 5-seed `pass@1` / composite* (`>= 12` disjoint validation tasks, 0 file-presence points). Generative theorem-proving `pass@1` on hard MiniF2F theorems on a 7B model cannot realistically jump straight from 12.5% to 60%, so its exact honest ceiling is noted explicitly.

### Tier 1 — Complex (Hard / Unseen / Order-Sensitive — Target **~60–75%**)

| Model / Specialist | Metric | Today (Verified Receipt) | Wave 2 (Fast Win) | Wave 3 (Scale-Up) | Wave 4 (Target) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **QuantumLM 7B** | Real 5-seed composite (0 file-presence pts) | `36.41%` | `>= 48.0%` | `>= 60.0%` | `>= 65.0%` |
| **QuantumLM 7B** | Honest AUROC (`N >= 48` dedup) | `TBD (CPU Wave 1)` | `>= 0.65` | `>= 0.72` | `>= 0.76` |
| **LeanLM Trap v3 (`tactic_reverse`)** | Unseen eval AUROC (64 traps) | `0.493` (chance) | `>= 0.62` | `>= 0.72` | `>= 0.75` |
| **LeanLM Trap v3 (`lemma_subst`)** | Unseen eval AUROC (64 traps) | `0.613` | `>= 0.66` | `>= 0.72` | `>= 0.75` |
| **GwenLaya v4 `Qwen3.5-9B`** | Fresh F Python+Math (selective + gate) | `47.2%` (raw bf16) | `>= 54.0%` | `>= 60.0%` | `>= 62.0%` |
| **LeanLM Prover 7B** *(honest note)* | MiniF2F-Test greedy/2-turn `pass@1` (0 sorry) | `12.5%` (`6/48`) | `>= 16.0%` | `>= 22.0%` | `>= 28.0%` |

### Tier 2 — Standard (Multi-Domain / Verified Code — Target **~80–86%**)

| Model / Specialist | Metric | Today (Verified Receipt) | Wave 2 (Fast Win) | Wave 3 (Scale-Up) | Wave 4 (Target) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LeanLM Trap v3 (Overall)** | Unseen eval AUROC (192 traps) | `0.638` `[0.582, 0.693]` | `>= 0.72` | `>= 0.78` | `>= 0.80` |
| **BioLM 7B (B2 `>= 12` val)** | Honest 5-seed composite | `85.48%` | `>= 87.0%` | `>= 88.5%` | `>= 89.0%` |
| **BioLM 7B** | Honest AUROC (`N >= 48` dedup) | `TBD (CPU Wave 1)` | `>= 0.78` | `>= 0.82` | `>= 0.85` |
| **PhysLM 7B** | 5-seed on expanded `>= 12` disjoint tasks | `87.16%` *(8-task caveat)* | `>= 80.0%` *(re-score)* | `>= 84.0%` | `>= 86.0%` |
| **Rust / Verus 7B** | Honest AUROC (`N >= 48` dedup) | `TBD (CPU Wave 1)` | `>= 0.78` | `>= 0.83` | `>= 0.86` |
| **GWAYA-Lite 3B + A3 loop** | MBPP-sanitized `pass@1` (`n=257`) | `80.16%` (`E16`) | `>= 82.0%` | `>= 84.0%` | `>= 85.0%` |

### Tier 3 — Well-Improved / Mature (Target **> 90%**)

| Model / Specialist | Metric | Today (Verified Receipt) | Wave 2 (Fast Win) | Wave 3 (Scale-Up) | Wave 4 (Target) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SecLM CVE Reviewer 7B** | Dedup CVE AUROC (`145` clean pairs) | `0.9257` *(Run 7C `0.9671`)* | `>= 0.945` | `>= 0.960` | `>= 0.970` |
| **Rust / Verus 7B** | 5-seed task + `cargo test` (`>= 12` val) | `97.60%` | `>= 96.5%` | `>= 98.0%` | `>= 98.5%` |
| **GWAYA-Lite 7B + A3 + RFT v2** | MBPP-sanitized `pass@1` (`n=257`) | `85.60%` (`E16`) | `>= 88.0%` | `>= 90.0%` | `>= 91.0%` |
| **GWAYA Gate Precision (1.5B/3B/7B)** | Precision of `VERIFIED` vs hidden tests | `92.6% / 92.8% / 94.8%` | `>= 94% / 95% / 96%` | `>= 95% / 96% / 97%` | `>= 96% / 97% / 97.5%` |
| **Python JEPA-X² + GWAYA-7B** | Expanded `>= 48`-task oracle `pass@1` | `100%` *(12/12 ref)* | `>= 88.0%` | `>= 92.0%` | `>= 94.0%` |

---

## 3. More Training · More Data · Better Models (Within `<= $150/mo` GCP Cap)

- **More Data:**
  1. Deduplicated **Mathlib v4.34** declarations (PR `#1175` `harvest_mathlib_lean4_declarations`).
  2. **GWAYA-verified fail-closed DPO pairs** (`build_gwaya_dpo_preference_pair` from PR `#1176` + `callensxavier/gwaya-v3-verified-report`, strictly excluding trivial placeholders).
  3. Expanded **`>= 12` disjoint validation tasks** for Rust, Quantum, and Phys (matching Bio B2) to eliminate the 2-task / 3-task overfit failure.
  4. **Balanced negative mix:** 50% Run 8 original hard negatives + 50% Trap v3 negatives (`--trap-neg-ratio 0.5`).
- **More Training:**
  1. LeanLM Run 4: **`400 → 1,000–1,200` steps**, GradCache `B=16`, cosine LR, `ker(V_0)` Dual-P0 (`||BAV_0^T||_F < 1e-5`, WikiText/LAMBADA NLL drift `<= +0.005`).
  2. GWAYA-RFT v2 (`scripts/run_experiment_E15_gwaya_rft.py` scaled from 1.5B → **3B / 7B** rank-16 QLoRA using only oracle-verified non-placeholder pairs).
  3. 2-turn Oracle-GRPO on Rust, Bio, and Quantum (`max_gpu_seconds <= 10800` per stage, Turing FP16 AMP with FP32 master weights).
- **Better Models (verified local/HF warm-start checkpoints):**
  - `callensxavier/jepa-rustlm-verus-v1`: `jepa_rustlm_7b_nf4_p0.pt`
  - `callensxavier/jepa-quantumlm-v1`: `jepa_quantumlm_7b_nf4_p0.pt`
  - `callensxavier/jepa-biolm-v1`: `jepa_bio_v2_7b_p0.pt` (fallback `jepa_biolm_7b_nf4_p0.pt`)
  - `callensxavier/jepa-seclm-v1`: `jepa_seclm_7b_nf4_p0.pt`
  - `GWAYA-Lite`: `qwen2.5-coder:1.5b`, `qwen2.5-coder:3b`, `qwen2.5-coder:7b-instruct` (Q4_K_M)
  - `GwenLaya v4` *(opt-in exploratory)*: `qwen3.5:4b`, `qwen3.5:9b` (direct single-tier selection — NO blind cascade!)

---

## 4. Four-Wave Execution Plan & FinOps Budget (`~18 GPU-h` ≈ `~$2.52 USD` Spot T4)

Fits inside the standard **4.5 h/day** (`17:00–22:00` Paris) Spot T4 window across 4 evenings (~`$0.63/day`):

- **Wave 1 — CPU Preflight, Baselines & GWAYA Audit (`0 GPU-h`, `$0.00`):**
  - Run `gcp_finops_status`, `local_disk_status`, `redis_stm_query`, `jepa_x_status`.
  - Refresh `scripts/analyze_jepa_x_auroc_diagnostics.py` and run `scripts/score_jepa_x2_honest_auroc.py --phase baseline` on CPU for Rust, Bio, Quantum (`N >= 48` dedup pairs).
  - Pre-register baseline JSON receipts in a PR before spending any GPU hour.
- **Wave 2 — T4 Fast Wins (`~4.5 GPU-h`, `~$0.63`):**
  - **LeanLM Run 4** (1.5B, `mean_last_hybrid`, `1,000` steps, `--trap-neg-ratio 0.5`, control + treatment, `~2.5 h`).
  - **GWAYA-Lite 3B/7B live check + RFT v2 pair harvesting** (`~2.0 h`).
- **Wave 3 — T4 7B Scale-Up (`~9.5 GPU-h`, `~$1.33`, 2 evenings):**
  - Pause HiveMind training governor & work generator during 7B runs (hold `>= 4,300 MiB` free VRAM), restart afterwards.
  - Execute `rust_verus` (`2.5 h`), `bio` B2 (`2.5 h`), `quantum` (`3.0 h`) via `scripts/launch_jepa_x2_t4_campaign.sh --scale 7b`, plus `seclm` DPO refresh (`1.5 h`).
- **Wave 4 — GWAYA-RFT v2 7B, Consolidation & VM Release (`~4.0 GPU-h`, `~$0.56`):**
  - Train GWAYA-RFT v2 on verified non-placeholder pairs (`~2.5 h`), run `gwaya_lite_live_check.py`, score all paired `delta_AUROC` receipts on CPU (`0 MiB` VRAM), archive `.pt` adapters to private GCS (`gcp_archive_state`), sync Redis STM (`redis_stm_sync`), open Results PR, and release idle VMs (`gcp_service_shutdown` / `scripts/release_gcp_gpu_and_cpu_vms.sh` with automatic `--keep-t4` self-host guard when invoked from `socreateai-agora-hermes-node1`).
