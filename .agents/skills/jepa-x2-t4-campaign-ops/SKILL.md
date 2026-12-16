---
name: jepa-x2-t4-campaign-ops
description: Executes and monitors the JEPA-X^2 Tesla T4 GPU-training / CPU-inference campaign (Rust -> Bio -> Quantum honest AUROC with N>=48 pairs & 95% bootstrap CI) using the unified gcp-control-center MCP server, shared .agents-shared skills, and HiveMind PR #1173 launch kit while enforcing AGENTS.md FinOps ($150/mo) and T4 VRAM (>= 4,300 MiB) guardrails.
---
# JEPA-X² (`JEPA-X^2`) Tesla T4 Campaign Ops Skill (`jepa-x2-t4-campaign-ops`)

Shared operational skill compatible with both **Claude Code** and **Antigravity (`agy` CLI / App / IDE / Remote Control)**. To link into the unified `.agents-shared/` workspace:

```bash
ln -sfn "$(pwd)/.agents/skills/jepa-x2-t4-campaign-ops" "$HOME/.agents-shared/skills/jepa-x2-t4-campaign-ops"
bash "$HOME/.agents-shared/sync_links.sh"
```

---

## 1. Unified `gcp-control-center` MCP Tool Choreography

Use the registered **`gcp-control-center`** MCP server (11 tools, canonical source `AutoevolveAI/mcp_gcp_control_center_server.py`) together with the **Data Agent Kit** (`gen-lang-client-0625573011`, `us-central1`, Firestore & Cloud Storage) in this exact order:

1. **Preflight & FinOps Check (CPU / Read-Only):**
   - Call `gcp_finops_status` to verify monthly burn stays strictly inside **`<= 150 USD/mo`**, zero idle On-Demand Cloud TPUs, and zero unused static IPs (`34.54.227.33` preserved).
   - Call `local_disk_status` to confirm free space on `/mnt/data` / `/mnt/disks/disk-socrateai-local-1` before pulling or saving `~40 MB` `.pt` adapters.
   - Call `redis_stm_query` to check the latest session handoffs from the centralized GCP Redis STM.
   - Call `jepa_x_status` to confirm T4 VRAM headroom **`>= 4,300 MiB` free** and confirm `/opt/hivemind/t4/` is untouched.
2. **Start Spot T4 (if stopped) & Launch Warm-Start Training (`Rust → Bio → Quantum`):**
   - If the T4 training node (`socreateai-agora-hermes-node1`, `us-east4-b`) is stopped, call `gcp_service_start`.
   - Do **NOT** re-run PhysLM (`87.16` 5-seed met in PR #1172) or M4.2 d256 (already logged in PR #1172).
   - Execute stages strictly in order via `jepa_x_train` or [`scripts/launch_jepa_x2_t4_campaign.sh`](../../../scripts/launch_jepa_x2_t4_campaign.sh):
     1. **`rust_verus`** (`2.5 h` cap): warm-start `callensxavier/jepa-rustlm-verus-v1` (`jepa_rustlm_7b_nf4_p0.pt`), Honest AUROC Gate 1 `>= 0.82` (`CI_lo >= 0.72`) → Target `>= 0.88` (`CI_lo >= 0.80`).
     2. **`bio`** (`2.5 h` cap): warm-start `callensxavier/jepa-biolm-v1` (`jepa_bio_v2_7b_p0.pt`, fallback `jepa_biolm_7b_nf4_p0.pt`), B2 `>= 12` disjoint validation tasks, Honest AUROC Gate 1 `>= 0.78` → Target `>= 0.85`, 5-seed `85.48 -> >= 87.5 / 89.0`.
     3. **`quantum`** (`3.0 h` cap): warm-start `callensxavier/jepa-quantumlm-v1` (`jepa_quantumlm_7b_nf4_p0.pt`), PR #1161 real local pytest + `rx_decomp` dedup (`0` file-presence points), Honest AUROC Gate 1 `>= 0.72` → Target `>= 0.80`, real 5-seed `36.41 -> >= 55.0 / 68.0`.
3. **Zero-VRAM CPU Inference & Honest AUROC Verification (`0 MiB` GPU):**
   - Call `jepa_x_infer` on CPU (`CUDA_VISIBLE_DEVICES=""`, `OLLAMA_NUM_GPU=0`) and verify deterministic domain oracles (`rust_verus_oracle_verifier.py`, `biolm_oracle_verifier.py`, `quantumlm_oracle_verifier.py`).
   - Enforce the **Honest-AUROC Contract**: `N >= 48` deduplicated held-out pairs (`>= 24` oracle-verified passes + `>= 24` real oracle-rejected near-miss `I7` / semantic decoys, n-gram Jaccard `< 0.85`), paired **warm-start baseline vs treatment $\Delta\text{AUROC}$** with `10,000`-resample 95% bootstrap CI, and **5-Gate Monotonic Promotion Ratchet** (`||BAV_0^T||_F < 1e-5`, Dual-Prose `<= +0.005`, `RankMe >= 85.0`).
4. **Archive, Sync STM, Open Results PR & Release GPU/CPU VMs:**
   - Call `gcp_test_all` to confirm gateway/service health.
   - Call `gcp_archive_state` (and upload `~40 MB` `.pt` adapters to private GCS `gs://socrateai-datalake-gen-lang-client-0625573011/hivemind_la_ruche_vault/jepa_x/t4_runs/` — never commit binaries to Git).
   - Call `redis_stm_sync` to persist the campaign SHA-256 receipt summary into centralized GCP Redis STM so both `agy` and Claude Code see the result immediately.
   - Open Results PR `results/jepa-x2-rust-bio-quantum-auroc-2026-12-16` with sealed JSON receipts.
   - Call `gcp_service_shutdown` (or `bash scripts/release_gcp_gpu_and_cpu_vms.sh`) to release/stop the GPU & CPU VMs immediately upon completion.

---

## 2. Canonical References in HiveMind
- **Operational Handoff Brief:** [`docs/CLAUDE_CODE_HANDOFF_JEPA_X2_T4_CAMPAIGN_2026_12_16.md`](../../../docs/CLAUDE_CODE_HANDOFF_JEPA_X2_T4_CAMPAIGN_2026_12_16.md)
- **Sealed Machine-Readable Dispatch:** [`artifacts/experiments/CLAUDE_CODE_T4_CAMPAIGN_DISPATCH_2026-12-16.json`](../../../artifacts/experiments/CLAUDE_CODE_T4_CAMPAIGN_DISPATCH_2026-12-16.json)
- **Hardened T4 Launcher:** [`scripts/launch_jepa_x2_t4_campaign.sh`](../../../scripts/launch_jepa_x2_t4_campaign.sh)
