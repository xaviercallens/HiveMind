<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# GWAYA (`GWAYA-GwenLayaOpenModel`) × JEPA-X² Integration

> **Upstream repository:** `https://github.com/xaviercallens/GWAYA-GwenLayaOpenModel` (MIT)  
> **Vendored auditor:** `third_party/gwaya/ast_audit.py` (pinned SHA-256 verified by `tests/test_e15_gate.py`)  
> **Runtime module:** `src/hivemind/jepa/gwaya_jepa_x2_bridge.py` (torch-free, `0 MiB` VRAM, preserves the 11-entry `JEPA_X_SPECIALIST_REGISTRY` contract)

## 1. Why integrate GWAYA as Stage-0 Gate + Direct Tier Planner?

Empirical receipts from HiveMind **E15/E16** and **GwenLaya v4** (rev 3.10.0–3.13.0) establish three facts:

| Benchmark / Tier | Raw `pass@1` | `+GWAYA Loop` | Delta (Gained / Lost) | Gate Precision | Evidence |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **E15** `Qwen2.5-Coder-1.5B` (MBPP `n=257`) | `65.76%` | `72.76%` (`73.93%` w/ RFT) | `+7.00 pt` (`+8.17 pt`) | — | `E15_gwaya_rft_report.json` |
| **E16** `GWAYA-Lite 1.5B` Q4_K_M (T4) | `64.59%` | `73.15%` | `+8.56 pt` (`22 / 0`, `p=4.77e-7`) | `92.61%` | `E16_gwaya_lite_t4_report.json` |
| **E16** `GWAYA-Lite 3B` Q4_K_M (T4) | `72.76%` | `80.16%` | `+7.39 pt` (`19 / 0`, `p=3.81e-6`) | `92.79%` | `E16_gwaya_lite_t4_report.json` |
| **E16** `GWAYA-Lite 7B` Q4_K_M (T4) | `81.71%` | `85.60%` | `+3.89 pt` (`10 / 0`, `p=1.95e-3`) | `94.83%` | `E16_gwaya_lite_t4_report.json` |
| **GwenLaya v4** `Qwen3.5` 4B / 9B (fresh F) | `42.7%` / `47.2%` | — | Confident-wrong `22.4% -> 14.7%` (Py), `7.8% -> 0.4%` (math) | — | Exploratory (TPU bf16; Q4_K_M not yet calibrated) |

Key design lessons enforced by `gwaya_jepa_x2_bridge.py`:
1. **Zero regressions (`a_only = 0`):** Every E16 tier gained 10–22 problems and lost 0 because GWAYA accepts only candidates passing both AST anti-placeholder inspection and an executed oracle.
2. **No blind 2B→4B→9B cascade:** GwenLaya v4 rev 3.10 measured a `1.74x` cost ratio with `-0.007` accuracy for a blind cascade. `select_gwaya_jepa_x2_plan` picks **one** VRAM-safe tier directly (preserving `>= 4,300 MiB` free T4 VRAM) plus Arm A3 sample-and-repair.
3. **Lightweight logistic calibration:** GwenLaya v4 found logistic regression on deterministic features matches the frozen neural Laya calibrator (`ΔAUROC = -0.004 [-0.015, +0.006]`). `compute_laya_calibrated_score` exposes a zero-VRAM logistic acceptance score with NaN/Inf rejection.
4. **Statement-lock alignment (PR #1175):** `evaluate_gwaya_stage0_gate` rejects silent theorem/function substitution and inline non-standard Lean 4 `axiom` declarations alongside placeholders.
5. **Non-placeholder DPO pairs:** `build_gwaya_dpo_preference_pair` refuses trivial placeholder negatives (`pass`, `...`, `sorry`, docstring-only) so T4 DPO/RFT trains strictly on real oracle-rejected near-misses.

## 2. FastAPI Endpoints (`src/hivemind/jepa/jepa_leanlm_server.py`)

- `GET /v2/jepa-x2/gwaya/models` — Returns `GWAYA_MODEL_TIERS` with measured E15/E16 & exploratory GwenLaya v4 metadata.
- `POST /v2/jepa-x2/gwaya/gate` — Runs fail-closed Stage-0 GWAYA verification (`python`, `lean4`, `rust`, `cpp`, `go`).
- `POST /v2/jepa-x2/gwaya/plan` — Combines the E8-certified JEPA-X² route with a VRAM-safe GWAYA tier & A3 repair plan.
