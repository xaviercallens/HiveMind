# Claude Code Execution Brief: JEPA-X² (`JEPA-X^2`) Tesla T4 Campaign — Rust, Bio & Quantum (Honest AUROC & Realistic 5-Seed Targets)

> **To:** Claude Code running on GCP Tesla T4 node `socreateai-agora-hermes-node1` (`us-east4-b`, project `gen-lang-client-0625573011`)  
> **From:** Antigravity Coordinator on behalf of Owner `@xaviercallens` (`2026-12-16`)  
> **Status:** **APPROVED TO EXECUTE IMMEDIATELY**  
> **Synced with Claude Code PRs #1171 & #1172:** We saw `PR #1171` (T4 rescue) and `PR #1172` (**PhysLM 5-seed `87.16` met**, `M4.2 d256` already logged, `Run 3` LeanLM driver ready). **Do NOT spend T4 hours re-running PhysLM or M4.2 here.**  
> **Owner Scope for This Campaign:** Focus strictly on **JEPA-X²** across **`Rust → Bio → Quantum`** to achieve **realistic, honest, improved AUROC** (tight 95% bootstrap CIs, zero data leakage, zero file-presence padding) and honest 5-seed execution scores, warm-starting from prior-campaign checkpoints.  
> **Machine-Readable Dispatch:** [`artifacts/experiments/CLAUDE_CODE_T4_CAMPAIGN_DISPATCH_2026-12-16.json`](../artifacts/experiments/CLAUDE_CODE_T4_CAMPAIGN_DISPATCH_2026-12-16.json)  
> **Executable Launcher:** [`scripts/launch_jepa_x2_t4_campaign.sh`](../scripts/launch_jepa_x2_t4_campaign.sh)  
> **Prerequisite Green PRs (`3/3 pass`, zero overlap with this PR):** **PR #1169** (`JEPA-X²` E8 certified router, $\ker(V_0)$ `TSV-M`, DiLoCo intervals) and **PR #1170** (6-stage continuous pipeline & roadmap).

---

## 0. Strict Honest-AUROC Measurement Contract (No Uninformative `n = 8` CIs!)

Per the Dec 13–14 measurement audit (`docs/roadmap/JEPA_X_MULTI_DOMAIN_ROADMAP_2026.md §0b`), old v2 AUROCs on `n = 8` tasks yielded `[0.27, 1.0]` CIs and were uninformative. Every **Rust, Bio, and Quantum** run in this **JEPA-X²** campaign MUST obey:

1. **Minimum Sample Size for Honest AUROC (`N >= 48` Held-Out Pairs per Domain):**
   - At least **`24` oracle-verified passing positives** vs **`24` real hard negatives** (oracle-rejected near-miss rollouts from the model + domain-specific semantic decoys — NEVER fixed-string templates, NEVER trivial random swaps, NEVER file-presence checks!).
   - Report **point AUROC + 95% bootstrap CI (`10,000` resamples)** AND **paired $\Delta\text{AUROC}$ (Treatment − Warm-Start Baseline)** on the exact same frozen held-out test set.
2. **Zero Leakage & Strict Deduplication:**
   - Filter out any near-duplicate against the training corpus (normalized SHA-256 + n-gram Jaccard `< 0.85` + `assign_deterministic_split != "train"`).
   - Select checkpoints strictly on a **disjoint validation split (`>= 12` tasks)** — never tune or pick checkpoints on the test split.
3. **5-Seed Means Only:**
   - Report **5-seed mean + min/max/95% CI** for task pass rates; never headline a single best draw.
   - Strip all non-model-dependent points (e.g., `0` file-presence points for Quantum; use real local pytest + `rx_decomp` dedup from PR #1161).
4. **How to Actually Lift Honest AUROC Inside $\ker(V_0)$:**
   - Warm-start from prior-campaign `.pt` checkpoints (never from scratch).
   - Mine **real oracle-rejected near-miss failures (`I7`)** from Turn-1 rollouts as hard negatives paired against oracle-verified passes for **execution-pairwise margin / DPO + Run8F hyperspherical uniformity (`RankMe >= 85`)** strictly projected by $P_0 = I - V_0^\top V_0$.

---

## 1. Non-Negotiable Hardware, FinOps & Compute-Split Guardrails (`AGENTS.md`)

- **Protected Path:** **NEVER** modify, overwrite, or delete `/opt/hivemind/t4/`.
- **VRAM Floor:** Maintain **`>= 4,300 MiB` free VRAM** on Tesla T4 (`15,360 MiB`), call `torch.cuda.empty_cache()` between stages, and use **Turing `float16` AMP with FP32 master weights** (NEVER `bfloat16` on T4).
- **GPU = Training ONLY | CPU = ALL Inference & Oracle Verification:** Run all GGUF inference (`OLLAMA_NUM_GPU=0`), AUROC scoring, and compiler/solver oracles with `CUDA_VISIBLE_DEVICES=""` (`0 MiB` GPU VRAM).
- **FinOps Ceiling (`<= 150 USD/mo`):** Total T4 GPU budget for all 3 stages is **`<= 8.0 h`** (`2.5h + 2.5h + 3.0h` = `~$1.12 USD` on Spot T4). Zero On-Demand TPUs. **Release/stop GPU & CPU VMs once receipts are pushed** via `scripts/release_gcp_gpu_and_cpu_vms.sh`.

---

## 2. Ordered 3-Stage JEPA-X² Campaign (`Rust → Bio → Quantum`)

| Stage | Domain | Existing Warm-Start Checkpoint (`callensxavier/*`) | Audited Honest Baseline | Honest AUROC Target (`N >= 48` pairs, 95% CI) | Honest 5-Seed Task Target (`>= 12` val tasks) | Max T4 Budget | CPU Oracle & Inference Tag (`0 MiB` VRAM) |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **1** | **Rust** (`rust_verus`) | `callensxavier/jepa-rustlm-verus-v1`: `jepa_rustlm_7b_nf4_p0.pt` / `jepa_rustlm_15b_p0.pt` | Task `97.60` (`8/8` Verus, `23/24` HumanEval-rs); **no `N>=48` honest AUROC yet** | **Gate 1:** `>= 0.82` (`CI_lo >= 0.72`)<br>**Target:** `>= 0.88` (`CI_lo >= 0.80`) | **Gate 1:** `>= 96.0%` 5-seed<br>**Target:** `>= 98.0%` (`0` cargo reg.) | `2.5 h` (`9000s`) | `scripts/rust_verus_oracle_verifier.py` + `cargo test --release` + `hivemind-jepa-rustlm:v2` |
| **2** | **Bio** (`bio`) | `callensxavier/jepa-biolm-v1`: `jepa_bio_v2_7b_p0.pt` (fallback `jepa_biolm_7b_nf4_p0.pt`) / `jepa_biolm_15b_p0.pt` | 5-seed mean **`85.48`** (B1 `78.30` rejected for 3-task val overfit); **old `n=8` AUROC invalid** | **Gate 1:** `>= 0.78` (`CI_lo >= 0.68`)<br>**Target:** `>= 0.85` (`CI_lo >= 0.76`) | **Gate 1:** `>= 87.5%` 5-seed (B2)<br>**Target:** `>= 89.0%` (`>= 12` val) | `2.5 h` (`9000s`) | `scripts/build_biolm_b2_tasks.py` + `scripts/train_jepa_x_biolm_b2.py` + `scripts/biolm_oracle_verifier.py` + `hivemind-jepa-biolm:v2` |
| **3** | **Quantum** (`quantum`) | `callensxavier/jepa-quantumlm-v1`: `jepa_quantumlm_7b_nf4_p0.pt` / `jepa_quantumlm_15b_p0.pt` | Real model-dependent 5-seed **`36.41`** (after stripping 15 file-presence pts); **old `n=8` AUROC invalid** | **Gate 1:** `>= 0.72` (`CI_lo >= 0.62`)<br>**Target:** `>= 0.80` (`CI_lo >= 0.70`) | **Gate 1:** `>= 55.0%` real 5-seed<br>**Target:** `>= 68.0%` (stretch `75%`, `0` file-presence pts) | `3.0 h` (`10800s`) | `scripts/quantumlm_oracle_verifier.py` (real pytest + `rx_decomp` dedup) + `hivemind-jepa-quantumlm:v2` |

### Exact Launch Commands for Claude Code

```bash
cd ~/HiveMind
git fetch origin
git checkout feat/claude-code-t4-gpu-campaign-launch-pr

# 0. Preflight dry-run (checks VRAM policy, protected dir guard, warm-start checkpoint list)
bash scripts/launch_jepa_x2_t4_campaign.sh --dry-run --stage rust_bio_quantum --scale 7b --auto-release-after

# 1. Stage 1 — Rust (record untouched warm-start baseline AUROC on N>=48 pairs FIRST, then train & re-score)
bash scripts/launch_jepa_x2_t4_campaign.sh --stage rust_verus --scale 7b --gpu-budget-seconds 9000

# 2. Stage 2 — Bio (B2 >= 12 disjoint validation tasks + N>=48 BioPython/GUDHI honest AUROC)
bash scripts/launch_jepa_x2_t4_campaign.sh --stage bio        --scale 7b --gpu-budget-seconds 9000

# 3. Stage 3 — Quantum (real local pytest + rx_decomp dedup + N>=48 Qiskit/Stim/QuTiP honest AUROC)
bash scripts/launch_jepa_x2_t4_campaign.sh --stage quantum    --scale 7b --gpu-budget-seconds 10800
```

*(Or run all 3 in sequence with automatic VM release on completion: `bash scripts/launch_jepa_x2_t4_campaign.sh --stage rust_bio_quantum --scale 7b --auto-release-after`.)*

---

## 3. Mandatory 5-Gate Monotonic Promotion Ratchet & Kill Criteria

Before promoting ANY Rust, Bio, or Quantum checkpoint into **JEPA-X²** (`TSV-M` $\ker(V_0)$ fusion from PR #1169):
1. **Null-Space Annihilation:** $\max_\ell \|B_\ell A_\ell V_{0,\ell}^\top\|_F < 10^{-5}$.
2. **Zero Prose Forgetting:** Dual-Prose (`WikiText-2` test + `LAMBADA`) NLL drift $\le +0.005$ nat.
3. **No Dimensional Collapse:** `RankMe >= 85.0`.
4. **Honest AUROC & 5-Seed Non-Regression:** `N >= 48` deduplicated held-out pairs, paired `delta_AUROC > 0` with reported 95% bootstrap CI, validation-selected on `>= 12` disjoint tasks, 5-seed mean non-regressing over audited baseline.
5. **Zero-VRAM CPU Inference & Security Hygiene:** CPU oracle verified with `CUDA_VISIBLE_DEVICES=""` (`0 MiB` GPU VRAM), `PRSecurityScanner risk=0`, zero private tokens.

- **Kill / Stop Rule:** If a treatment arm fails to beat its own untouched warm-start baseline on the frozen `N >= 48` honest AUROC set OR overfits (`val - test > 5 pts`), **report the honest negative result transparently** (`HOLD_REJECT_REGRESSION`), do NOT promote the checkpoint, and move cleanly to the next stage.

---

## 3.5. Unified `gcp-control-center` MCP & `.agents-shared/` Integration

When running with the unified **`gcp-control-center`** MCP server (11 tools) and shared `.agents-shared/` skills (`agy` ↔ Claude Code) enabled:

1. **Symlink the repo skill into `.agents-shared/skills/`** (optional 1-time sync):
   ```bash
   ln -sfn ~/HiveMind/.agents/skills/jepa-x2-t4-campaign-ops ~/.agents-shared/skills/jepa-x2-t4-campaign-ops
   bash ~/.agents-shared/sync_links.sh
   ```
2. **Preferred MCP Tool Sequence:**
   - **Preflight:** `gcp_finops_status` → `local_disk_status` → `redis_stm_query` → `jepa_x_status` (verify `>= 4,300 MiB` free VRAM & `<= 150 USD/mo`).
   - **Train (GPU):** `gcp_service_start` (if T4 stopped) → `jepa_x_train` (or `bash scripts/launch_jepa_x2_t4_campaign.sh --stage rust_bio_quantum`).
   - **Verify (CPU `0 MiB` VRAM):** `jepa_x_infer` + domain CPU oracles (`N >= 48` honest AUROC + 95% CI) → `gcp_test_all`.
   - **Persist & Release:** `gcp_archive_state` (GCS / Data Agent Kit) → `redis_stm_sync` (log sealed receipt summary to centralized GCP Redis STM) → open Results PR → **`gcp_service_shutdown`** (or `bash scripts/release_gcp_gpu_and_cpu_vms.sh`).

---

## 4. Reporting Back via GitHub PR & Mandatory VM Release

1. Upload `~40 MB` `.pt` adapters & raw logs ONLY to private GCS:
   `gs://socrateai-datalake-gen-lang-client-0625573011/hivemind_la_ruche_vault/jepa_x/t4_runs/` (never commit `.pt`, `.gguf`, or `.coverage` to Git).
2. Open a Results PR (`results/jepa-x2-rust-bio-quantum-auroc-2026-12-16`) containing:
   - SHA-256 sealed JSON receipts per stage (baseline vs treatment AUROC + 95% CIs, exact pair counts `N_pos`/`N_neg`, dedup stats, 5-seed task scores, `RankMe`, `||BAV_0^T||_F`, Dual-Prose deltas, CPU latency at `0 MiB` VRAM).
   - Post-campaign `JEPA-X²` `TSV-M` $\ker(V_0)$ fusion check (`merge_jepa_x2_tsvm_nullspace` once PR #1169 is merged).
3. **Release GPU & CPU VMs immediately after pushing receipts** (Owner standing directive):
   ```bash
   bash scripts/release_gcp_gpu_and_cpu_vms.sh --dry-run
   bash scripts/release_gcp_gpu_and_cpu_vms.sh
   ```
