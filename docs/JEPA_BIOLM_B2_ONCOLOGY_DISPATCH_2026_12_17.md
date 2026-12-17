# JEPA-BioLM Amendment B2 Dispatch — Oncology Loops 1–10 Task Bank & T4 Queue (`2026-12-17`)

*Written 2026-12-17 by a language model (Antigravity / Gemini). Not human-checked. Companion to `PR #1173`, `PR #1178`, `PR #1180`, `PR #1181` (Rust/Verus & Quantum B2 banks), and `PR #1182` (within-cluster near-miss DPO/SimPO). Zero file overlap with all open PRs.*

## Why This PR
`JEPA-BioLM` (`jepa_bio_v2_7b_p0.pt`, 5-seed `85.48`) regressed in Amendment B1 (`78.30`, `NOT_MET`, PR `#1158`) because:
1. Validation selection ran on only **3 tasks** (overfitting validation `48 → 96` while held-out test fell `85.48 → 78.30`).
2. `scripts/build_biolm_b2_tasks.py` emits trivial `return None` stubs as `wrong_code`, which get rejected by `PR #1176`'s GWAYA gate and cannot sharpen near-miss semantic discrimination.
3. While `PR #1181` supplied 24-task B2 banks (`12 val + 12 test`) for **Rust/Verus** and **Quantum**, **BioLM** lacked an equivalent length-deconfounded, post-`d3e0aeb` bioinformatics task bank.

## What Is Added (0 File Overlap with Open PRs)
- **`scripts/biolm_b2_task_bank.py`** — **36 pure-stdlib oncology bioinformatics tasks** (`12 train` + `12 validation` + `12 test_ext`) drawn strictly from post-`d3e0aeb` functions in `xaviercallens/SocrateAI-Scientific-Oncology-Epigenetics` (Loops 1–10: Breslow Cox PH, null Rao score, Harrell C-index, inverse-variance FE & DerSimonian-Laird RE meta-analysis, Cochran $Q$/$I^2$, stratified score pooling, Phipson-Smyth permutations, tie-aware AUROC/Spearman, expression-matched pools, single-cell sparse TSV parsing & cell-weighted pseudobulk, DESeq2 size factors, AJCC stage, MAF driver filtering, TCGA patient dedup, OncoGraph leak checks).
  - **Oracle-verified (`python3 -I`):** `36/36` `reference_code` PASS, `36/36` subtle single-bug `wrong_code` FAIL, `0` trivial stubs.
  - **Contamination-free:** `0` overlap with the 10 unique / 11 `d3e0aeb` BioLM-seen functions; max `difflib` vs the 8 historical BioLM test tasks = **`0.4651`** (`< 0.85`); max char 5-gram Jaccard = **`0.0904`** (`< 0.85`); max cross-split 5-gram Jaccard = **`0.4222`**.
  - **Length-deconfounded:** `AUROC_len` = `0.5189` (char), `0.5181` (line), `0.5201` (token) — all `|AUROC − 0.50| <= 0.02`.
  - **Sealed `tasks_sha256`:** `c3d6ea49770c994c1d6215a44e1ccf27958436c5dce22a94b5c420d0b6fcc3eb`.
  - **Candidate JSONL (`validation,test_ext`):** `129` real-oracle-labelled candidates (`74` pos, `55` neg, `24` independent clusters — `>= 48` Honest-AUROC contract).
- **`artifacts/experiments/T4_biolm_b2_oncology_queue.json`** — turnkey queue for `scripts/run_t4_benchmark_queue.py` (`<= 9,000 s` / `2.5 h`, `>= 11,800 MiB` free for 7B start, `>= 4,300 MiB` headroom floor, NF4 + FP16 AMP, zero `/opt/hivemind/t4/` writes).
- **`tests/test_biolm_b2_task_bank.py`** — fast CPU pytest covering all verification invariants, Amendment B2 `--check-only` gate, candidate JSONL schema, and queue manifest integrity.

## Execution on `socreateai-agora-hermes-node1` (Tesla T4)
```bash
# 1. CPU preflight (0 MiB VRAM)
python3 scripts/biolm_b2_task_bank.py --verify
python3 scripts/biolm_b2_task_bank.py --export-b2-json /tmp/biolm_b2.json
python3 scripts/train_jepa_x_biolm_b2.py --tasks-json /tmp/biolm_b2.json --check-only

# 2. Launch full 5-step Amendment B2 queue when Tesla T4 is free (pause HiveMind governor first)
python3 scripts/run_t4_benchmark_queue.py \
  --queue artifacts/experiments/T4_biolm_b2_oncology_queue.json \
  --log artifacts/experiments/T4_biolm_b2_oncology_queue_log.json \
  --hours 4.0

# 3. Optional (once PR #1182 & PR #1177 merge): within-cluster near-miss SimPO/DPO & honest AUROC
python3 scripts/train_jepa_x2_nearmiss_dpo_t4.py \
  --domain bio --mode simpo \
  --candidates artifacts/experiments/E_JEPAX2_BIO_B2_ONCOLOGY_ALL36_CANDIDATES_2026-12-17.jsonl \
  --min-val-clusters 12 --dry-run
```

## Return Receipt to Oncology Repo
Once the T4 queue finishes, copy `E_JEPAX_BQ_B2_ONCOLOGY_RESCORE_2026-12-17.json` (and any paired honest-AUROC JSON) back into `SocrateAI-Scientific-Oncology-Epigenetics` via:
```bash
python3 sim/jepa_biolm_loop_bridge.py --ingest-t4-receipt E_JEPAX_BQ_B2_ONCOLOGY_RESCORE_2026-12-17.json \
  --out-facts results/jepa_biolm_b2_external_20261217_facts.md
```
