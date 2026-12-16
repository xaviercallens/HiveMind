# Claude Code Execution Brief: JEPA-X² (`JEPA-X^2`) 6-Stage Tesla T4 GPU Campaign (`2026-12-16`)

> **To:** Claude Code running on GCP Tesla T4 node `socreateai-agora-hermes-node1` (`us-east4-b`, project `gen-lang-client-0625573011`)  
> **From:** Antigravity Coordinator on behalf of Owner `@xaviercallens`  
> **Status:** **APPROVED TO EXECUTE IMMEDIATELY**  
> **Machine-Readable Dispatch:** [`artifacts/experiments/CLAUDE_CODE_T4_CAMPAIGN_DISPATCH_2026-12-16.json`](../artifacts/experiments/CLAUDE_CODE_T4_CAMPAIGN_DISPATCH_2026-12-16.json)  
> **One-Command Launcher:** [`scripts/launch_jepa_x2_t4_campaign.sh`](../scripts/launch_jepa_x2_t4_campaign.sh)  
> **Prerequisite Green PRs (both `3/3 CI pass` & `MERGEABLE`):**
> - **PR #1169** — `JEPA-X²` certified `int8` E8 11-specialist router, $\ker(V_0)$ `TSV-M` whitening, `/v2/jepa-x2/*` FastAPI, and DiLoCo outward-rounded interval certifier.
> - **PR #1170** — 6-stage continuous GPU-train / CPU-infer pipeline (`jepa_x2_continuous_pipeline.py`), Stage-2 deterministic CPU Python oracle (12 tasks, `12/12` ref pass / `12/12` decoy reject), and continuous roadmap `docs/roadmap/JEPA_X2_CONTINUOUS_LOOP_ROADMAP_2026_2027.md`.

---

## 0. Non-Negotiable Hardware, Cost & Security Guardrails (`AGENTS.md`)

1. **Protected Directory:** **NEVER** modify, overwrite, or delete `/opt/hivemind/t4/`.
2. **VRAM Headroom Guard:** Maintain **`>= 4,300 MiB` free VRAM** on the Tesla T4 (`15,360 MiB` total) when peer inference services are running (use `wait_for_polite_t4_window` / `scripts/t4_gpu_lease.py`), and always call `torch.cuda.empty_cache()` between stages.
3. **Turing SM 7.5 Precision Rule:** On Tesla T4, ALWAYS use **`float16` AMP with FP32 master weights** (NEVER `bfloat16`).
4. **Strict Compute Split:**
   - **GPU = Training ONLY** (warm-starting strictly from prior campaign `.pt` checkpoints — never from scratch).
   - **CPU = ALL Inference & Oracle Verification** (`CUDA_VISIBLE_DEVICES=""`, `OLLAMA_NUM_GPU=0`, `0 MiB` GPU VRAM steady state).
5. **FinOps Ceiling (`<= 150 USD/mo`):** Zero On-Demand Cloud TPUs, zero paid static external IPs, hard per-stage GPU wall-clock cap `<= 3h` (`10,800s`), and **release/stop idle GPU & CPU VMs when the campaign completes** via `scripts/release_gcp_gpu_and_cpu_vms.sh`.
6. **Public Hygiene & Anti-Overfitting:**
   - Zero private tokens in any code, log, receipt, or commit.
   - Never commit `.pt`, `.gguf`, or `.coverage` files to Git; upload `~40 MB` `.pt` adapters only to private GCS `gs://socrateai-datalake-gen-lang-client-0625573011/hivemind_la_ruche_vault/jepa_x/` (and `callensxavier/*` on HF Hub only after all 5 gates pass).
   - Enforce disjoint `(train, validation, test)` splits (`>= 12` validation tasks, `assign_deterministic_split != "train"`) and report **5-seed means** (never best single draw).

---

## 1. Step-by-Step Execution Order for Claude Code

### Step A — Sync Repository & Verify Preflight (CPU, `0 MiB` GPU)
```bash
cd ~/HiveMind
git fetch origin
# If PR #1169 and PR #1170 are merged by owner, pull main; otherwise verify local scripts:
git status -sb
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
bash scripts/launch_jepa_x2_t4_campaign.sh --dry-run --stage all
```

### Step B — Stage 0 Warm-Up Gate: `M4.2` T4 Small-Case Re-Run (`< 3 min` T4)
Closes the Dec 14 `M4.2` gap (`RankMe 18.6/15.9 < 20` before the Turing `float16` AMP fix merged in PR #1160):
```bash
bash scripts/launch_jepa_x2_t4_campaign.sh --stage m42
```
**Gate to continue:** `RankMe > 20.0`, `||BAV_0^T||_F < 1e-5`, `amp_dtype == "float16"`, receipt written to `artifacts/experiments/CHALLENGE_X_T4_RTX2070_SMALL_CASE_RECEIPT.json`.

---

### Step C — 6-Stage Ordered Warm-Start Campaign (`Lean → Python → Rust → Bio → Physics → Quantum`)

Execute **strictly in order**, promoting each stage through the **5-Gate Monotonic Ratchet** before advancing to the next stage:

| Stage | Domain | Existing Warm-Start Checkpoint (`$JEPA_CKPT_DIR` or HF `callensxavier/*`) | GPU Train Budget (T4) | Gate 1 | Prod Target (5-seed) | CPU Inference Tag (`OLLAMA_NUM_GPU=0`) & Oracle (`0 MiB` VRAM) |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | **Lean 4** (`lean4`) | `callensxavier/jepa-leanlm-v3`: `jepa_leanlm_run8d_7b_p0_kernel_grpo.pt` & `jepa_leanlm_run8f_15b_uniformity_dual_p0.pt` | `3 h` (`10800s`) | **`80.0%`** | **`90.0%`** | `jepa-leanlm:v2` + `scripts/benchmark_lean_trap_v3.py` (dedup `assign_deterministic_split != 'train'`) + `lake env lean` |
| **2** | **Python** (`python`) | `callensxavier/jepa-seclm-v1`: `jepa_security_v2_7b_p0.pt` & `jepa_seclm_15b_p0.pt` | `2 h` (`7200s`) | **`88.0%`** | **`95.0%`** | `hivemind-jepa-seclm:v2` + `scripts/python_jepa_x2_oracle_verifier.py` (12 tasks incl. `cwe611` XXE; fallback `scripts/seclm_cve_oracle_verifier.py`) |
| **3** | **Rust** (`rust_verus`) | `callensxavier/jepa-rustlm-verus-v1`: `jepa_rust_verus_v2_7b_p0.pt` & `jepa_rustlm_15b_p0.pt` | `2 h` (`7200s`) | **`98.0%`** | **`99.0%`** | `hivemind-jepa-rustlm:v2` + `scripts/rust_verus_oracle_verifier.py` + `cargo test --release` (`rusty-SUNDIALS`, `fenris-cmrr`) |
| **4** | **Bio** (`bio`) | `callensxavier/jepa-biolm-v1`: `jepa_bio_v2_7b_p0.pt` & `jepa_biolm_15b_p0.pt` | `2 h` (`7200s`) | **`89.0%`** | **`93.0%`** | `hivemind-jepa-biolm:v2` + `scripts/train_jepa_x_biolm_b2.py` (`>= 12` val guard) + `scripts/biolm_oracle_verifier.py` |
| **5** | **Physics** (`phys`) | `callensxavier/jepa-physlm-sundials-v1`: `jepa_phys_v2_7b_p0.pt` & `jepa_physlm_15b_p0.pt` | `2 h` (`7200s`) | **`89.0%`** | **`93.0%`** | `hivemind-jepa-physlm:v2` + `scripts/physlm_sundials_oracle_verifier.py` (5-seed + `phys_test_kepler_conservation`) |
| **6** | **Quantum** (`quantum`) | `callensxavier/jepa-quantumlm-v1`: `jepa_quantum_v2_7b_p0.pt` & `jepa_quantumlm_15b_p0.pt` | `3 h` (`10800s`) | **`65.0%`** | **`80.0%`** | `hivemind-jepa-quantumlm:v2` + `scripts/quantumlm_oracle_verifier.py` (real local pytest + dedup `rx_decomp`, `N > 250`) |

**Run one stage at a time (recommended for clean checkpoints & receipts):**
```bash
bash scripts/launch_jepa_x2_t4_campaign.sh --stage lean4 --scale 7b --gpu-budget-seconds 10800
bash scripts/launch_jepa_x2_t4_campaign.sh --stage python --scale 7b --gpu-budget-seconds 7200
bash scripts/launch_jepa_x2_t4_campaign.sh --stage rust_verus --scale 7b --gpu-budget-seconds 7200
bash scripts/launch_jepa_x2_t4_campaign.sh --stage bio --scale 7b --gpu-budget-seconds 7200
bash scripts/launch_jepa_x2_t4_campaign.sh --stage phys --scale 7b --gpu-budget-seconds 7200
bash scripts/launch_jepa_x2_t4_campaign.sh --stage quantum --scale 7b --gpu-budget-seconds 10800
```
*(Or execute the full sequence end-to-end with automatic VM release at completion: `bash scripts/launch_jepa_x2_t4_campaign.sh --stage all --scale 7b --auto-release-after`.)*

---

## 2. Mandatory 5-Gate Monotonic Promotion Ratchet (Per Stage)

Do **NOT** promote a checkpoint or overwrite the prior warm-start unless **ALL 5 gates pass**:
1. **Null-Space Annihilation:** $\max_\ell \|B_\ell A_\ell V_{0,\ell}^\top\|_F < 10^{-5}$.
2. **Zero Prose Forgetting:** Dual-Prose (`WikiText-2` test + disjoint `LAMBADA`) NLL drift $\le +0.005$ nat.
3. **No Dimensional Collapse:** `RankMe >= 85.0`.
4. **Honest 5-Seed Generalization:** `eval_seeds >= 5`, `validation_tasks >= 12`, zero train/test overlap, and strictly non-regressing 5-seed mean over the audited baseline.
5. **Zero-VRAM CPU Inference & Security Hygiene:** CPU oracle verified with `CUDA_VISIBLE_DEVICES=""` (`0 MiB` GPU VRAM), `PRSecurityScanner risk=0`, zero private tokens.

- If all safety gates pass and `five_seed_mean >= gate1`: **PROMOTE**, sync `.pt` to private GCS datalake, and advance to the next stage.
- If safety gates pass and `baseline <= five_seed_mean < gate1`: run **1** Turn-2 hard-negative diagnostic repair retry (`RETRY_WITH_TURN2_HARD_NEGATIVES`), then record the honest receipt regardless of outcome.
- If any safety gate fails or score regresses: **HOLD / REJECT** (`HOLD_REJECT_REGRESSION`) — never overwrite the baseline checkpoint!

---

## 3. Reporting Back via GitHub PR & Releasing VMs When Done

When your run finishes (or reaches a clean stopping point after Stages 1–2 / 3–4 / 5–6):
1. **Sync `.pt` adapters & raw logs to private GCS datalake** (never commit binaries to Git):
   ```bash
   gcloud storage cp /tmp/jepa_x2_t4_campaign_*/summary.json \
     gs://socrateai-datalake-gen-lang-client-0625573011/hivemind_la_ruche_vault/jepa_x/t4_runs/
   ```
2. **Open a Results PR on `xaviercallens/HiveMind`** (branch `results/jepa-x2-t4-campaign-2026-12-16`) containing ONLY:
   - Updated SHA-256 sealed JSON receipts under `artifacts/experiments/` (including `CHALLENGE_X_T4_RTX2070_SMALL_CASE_RECEIPT.json` and per-stage 5-seed receipts),
   - A concise markdown summary table of observed before/after 5-seed scores, `RankMe`, `||BAV_0^T||_F`, prose drift, and CPU inference latencies,
   - Zero `.pt`/`.gguf`/`.coverage` files and verified `uv run pytest` + `PRSecurityScanner risk=0`.
3. **Release GPU & CPU VMs once receipts are pushed** (Owner standing directive):
   ```bash
   bash scripts/release_gcp_gpu_and_cpu_vms.sh --dry-run
   # Once dry-run output is verified (preserves 34.54.227.33 & never deletes persistent disks):
   bash scripts/release_gcp_gpu_and_cpu_vms.sh
   ```
