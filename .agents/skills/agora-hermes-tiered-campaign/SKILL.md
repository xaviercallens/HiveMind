---
name: agora-hermes-tiered-campaign
description: Runs the 4-wave Agora Hermes (socreateai-agora-hermes-node1) Tesla T4 improvement campaign targeting ~60% (complex), ~80% (standard), and >90% (mature) across JEPA-X^2 (Lean, Rust, Bio, Quantum, Phys, SecLM) and GWAYA / GwenLaya v4 using the 11-tool gcp-control-center MCP server, PR #1176 GWAYA bridge, and PR #1177 Run 4 order-sensitive pooling & honest-AUROC scorer.
---
# Agora Hermes Tiered T4 Campaign Skill (`agora-hermes-tiered-campaign`)

Shared operational skill compatible with both **Claude Code** and **Antigravity (`agy` CLI / App / IDE / Remote Control)**. Link once into `~/.agents-shared/skills/`:

```bash
ln -sfn "$(pwd)/.agents/skills/agora-hermes-tiered-campaign" "$HOME/.agents-shared/skills/agora-hermes-tiered-campaign"
bash "$HOME/.agents-shared/sync_links.sh"
```

## 1. Execution Waves (`~18 GPU-h` total ≈ `~$2.52 USD` on Spot T4)

1. **Wave 1 (`0 GPU-h`, CPU):** Run `gcp_finops_status`, `local_disk_status`, `redis_stm_query`, `jepa_x_status`, regenerate `JEPA_X_AUROC_DIAGNOSTIC_ANALYSIS_2026-12-17.json`, and measure CPU baseline AUROC (`N >= 48` dedup pairs) for `rust_verus`, `bio`, `quantum`.
2. **Wave 2 (`~4.5 GPU-h`, Spot T4):** Run **LeanLM Run 4** (`mean_last_hybrid`, `1,000` steps, `--trap-neg-ratio 0.5`, control vs treatment) and verify **GWAYA-Lite 1.5B/3B/7B** (`scripts/gwaya_lite_live_check.py`) + harvest verified non-placeholder DPO pairs.
3. **Wave 3 (`~9.5 GPU-h`, Spot T4):** Pause HiveMind training governor & work generator (keep `>= 4,300 MiB` free VRAM), run 7B warm-start stages (`jepa_rustlm_7b_nf4_p0.pt`, `jepa_bio_v2_7b_p0.pt` / fallback `jepa_biolm_7b_nf4_p0.pt`, `jepa_quantumlm_7b_nf4_p0.pt`, `jepa_seclm_7b_nf4_p0.pt`) with `>= 12` disjoint validation tasks, restart governor afterwards.
4. **Wave 4 (`~4.0 GPU-h`, Spot T4 + CPU):** Train **GWAYA-RFT v2** on verified non-placeholder pairs, evaluate paired `delta_AUROC` on CPU (`0 MiB` VRAM), archive `.pt` adapters via `gcp_archive_state`, persist receipt summary via `redis_stm_sync`, open Results PR, and call `gcp_service_shutdown` (preserving `--keep-t4` when executed directly on `socreateai-agora-hermes-node1`).

## 2. Hard Invariants (`AGENTS.md`)
- NEVER touch `/opt/hivemind/t4/`.
- Hold `>= 4,300 MiB` free VRAM on Tesla T4; Turing `float16` AMP with FP32 master weights (never `bfloat16`).
- Monthly GCP budget cap `<= 150 USD/mo`; zero On-Demand Cloud TPUs; never commit `.pt` / `.gguf` / `.coverage`.
- Report any missed target honestly as `NOT MET` — never promote regressions.
