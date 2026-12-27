# Architecture Dossier & CPU Pre-Registration: JEPA-X³ / JEPA-X⁴, GWAYA v3 / v4, 4-Stage Cross-Family Judges, 3-Layer Sub-4GB Router & Deep-Tree AST PR Decomposer

**Date:** `2026-12-26` (revised `2026-12-27` after cross-harness review)
**Producer:** `agy` (Design stage — CPU-only prototype, Solution-B GitHub PR Loop)
**Target Repository:** `xaviercallens/HiveMind` (branched cleanly from `origin/main @ 0b7ca18`)
**Executable CPU Prototype:** [`src/hivemind/jepa/deeptree_pr_decomposer_gwaya3.py`](../src/hivemind/jepa/deeptree_pr_decomposer_gwaya3.py) + [`scripts/run_deeptree_gwaya3_cpu_benchmark.py`](../scripts/run_deeptree_gwaya3_cpu_benchmark.py)
**Sealed CPU Prototype Receipt:** [`artifacts/experiments/E_DEEPTREE_GWAYA3_CPU_BENCHMARK_2026-12-26.json`](../artifacts/experiments/E_DEEPTREE_GWAYA3_CPU_BENCHMARK_2026-12-26.json) (`receipt_sha256`: `2ca369ce66804dc28b000644a23d4ea39353c1dfd538359dd09654c55998189b`, `t4_gpu_used_mib = 0` & `cuda_active = false` recorded as CPU script constants)
**Pre-Registration Manifest:** [`artifacts/experiments/PREREG_E_DEEPTREE_GWAYA3_SUB4GB_2026-12-29.json`](../artifacts/experiments/PREREG_E_DEEPTREE_GWAYA3_SUB4GB_2026-12-29.json)

> **Epistemic Discipline:** No GPU was used, no tier is promoted, and no weight edits were run. VRAM figures below are **catalog estimates** combined with Loop 1's measured T4 baseline (`6,465 MiB` for `qwen3.5:9b` at 8K context + `~450 MiB` ambient resident processes, `PREREG_LOOP1.md`). Pillar B results come from **synthetic unit probes** (not yet replayed on Loop 1's 19 real false descriptions), and Pillar C is a **deterministic rule-filter / scoring prototype over candidate plans against a frozen AST fixture**.

---

## 1. Audited Sub-4GB Open-Weight Reasoning Models (Catalog Estimates & Turing `sm_75` Caveats)

All runtime VRAM figures below are **catalog estimates** (to be measured live before any GPU slot) under HiveMind's target profiles (`T4 15,360 MiB` with `>= 4,300 MiB` free floor + `450 MiB` ambient -> `10,610 MiB` usable; `RTX 2070 8,192 MiB`; `4,096 MiB` strict laptop GPUs; `32,768 MiB` unified Mac):

| Model (`Q4_K_M`) | Params / Disk / Est. Runtime 4K | License | Architecture & Context | Reported Strengths | Honest Caveats & Turing `sm_75` Guard | HiveMind Role |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **`microsoft/Phi-4-mini-flash-reasoning`** | `3.8B` / `~2.7 GiB` / `~3.8 GiB` | MIT | **SambaY** (`Mamba SSM + GMU + SWA + 1` global Diff-Attn, 64K, `arXiv:2507.06607`) | Near-linear latency to 32K under `vLLM`; `92.45%` Math500, `52.29%` AIME24, `45.08%` GPQA Diamond. | **Not universal Ollama GGUF**; **no FP8 on Turing `sm_75`**; `vLLM` default `gpu_memory_utilization=0.9` (~13.8 GB) breaks the T4 `4,300 MiB` floor unless explicitly capped; SambaY `sm_75` kernels + real VRAM **must be verified** (`vllm_verified=False` by default); English math-focused. | **Gated EN math/formal reasoner** strictly when `vllm_sm75_verified=True` and VRAM is capped. |
| **`Qwen/Qwen3-4B`** | `4.0B` / `~2.66 GiB` / `~3.4 GiB` | Apache 2.0 | GQA Transformer, 32K, native `/think` vs `/no_think` | Strong bilingual **FR/EN** general reasoning; native Ollama/`llama.cpp`. | Est. `~3.4–3.9 GiB` with 4K–8K KV cache -> spills on strict `4 GiB` GPUs unless using `Q3_K_M` or `Qwen3-1.7B`. | **Default Deep-Tree PR Planner** (bilingual FR/EN, Ollama native). |
| **`HuggingFaceTB/SmolLM3-3B`** | `3.08B` / `~2.05 GiB` / `~2.65 GiB` | Apache 2.0 | GQA + **`NoPE 3:1`**, 64K (`128K` YaRN), 100% open data (11.2T + APO) | Beats `Qwen3-4B-Base` on RULER 64K (`67.85` vs `60.29`) & 128K (`61.03` vs `47.23`); 6 languages (incl. FR); **non-Qwen family**. | Slightly behind `Phi-4-flash` / `Qwen3-4B` on competition math. | **Cross-Family Diff-vs-Claim Judge** (breaks Qwen-judging-Qwen bias). |
| **`Qwen/Qwen3-1.7B`** | `1.7B` / `~1.13 GiB` / `~1.55 GiB` | Apache 2.0 | Compact GQA Transformer, 32K, Ollama native | Strong sub-4B tool-calling restraint (`0.960` Agent / `1.000` Restraint); fits strict `4 GiB` GPUs. | Insufficient alone for multi-file complex diffs. | **JSON-Strict Micro-Router** & ultra-tight `4 GiB` judge fallback (`usable_vram_mib < 2,650`). |
| **`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`** | `1.5B` / `~1.12 GiB` / `~1.50 GiB` | MIT | Qwen2.5-1.5B distill | Lightweight baseline. | Superseded (`84.50%` Math500, `29.58%` AIME24). | **Historical negative baseline only**. |

---

## 2. System Evolution: JEPA-X³ -> JEPA-X⁴ & GWAYA v3 -> GWAYA v4

### 2.1 JEPA-X³ & JEPA-X⁴ (Representation Core, Critic & Tree Value Function — Never Standalone Generator)
- **JEPA-X³ (Good-View Invariants + Stable Latent Critic):**
  1. **Oracle-verified positive pairs (`arXiv:2610.39302`)** on a weighted non-degenerate co-occurrence graph (`arXiv:2611.16182`) replacing surface token corruption.
  2. **2-Stage Freeze + Deterministic `VICReg` + Latent `[MASK]` inside `ker(V_0)`** (`arXiv:2602.17162v4`): `#1302`'s CPU `V2` check verified the wiring by construction (`SANITY_CHECK_BY_CONSTRUCTION`, where `RankMe = 24.667` is the untrained frozen random base's rank and `0.0` drift holds by `requires_grad=False`); real downstream 7B LoRA gains remain to be tested on T4 `E17-v2`.
  3. **Gated ablations:** `SADL` (`arXiv:2611.21596`) strictly as an untested `B >= 64`/GradCache T4 hypothesis (`E-SADL-01`), and `SGDM (0.9)` strictly as a 3-seed Rust-B T4 ablation (`V3`).
  4. **Orthogonal Cross-Specialist Alignment ($Q \in O(k)$)** over `TSV-M` in `jepa_x2_router.py`, feeding a compact `100M–300M` INT8 CPU latent critic.
- **JEPA-X⁴ (Latent World-Model Planner & Distance-to-Green Value Head):**
  1. **Tree Value Function $V_\phi(z_{\text{state}}, z_{\text{goal}})$:** trained on real Loop 1+2 and Lean 4 trajectories to score partial PR states before running expensive test/generation steps.
  2. **`INTACT + Guarded-A-CBF` control branch:** `#1302`'s CPU `V4` check established shield safety by construction (`SHIELD_SAFETY_BY_CONSTRUCTION`, while the unshielded `INTACT` head was less safe than the scripted data-generating policy); multi-seed + MPC + `DOP853` evaluation is required before promotion (`INTACT-Zero` excluded as `UNVERIFIED_DEMO`).
  3. **Memory Compression Stack:** `3x` terminal KV sharing (`E7b-1`) + `E8`/`Golay-G24 Leech` compression (`PR #1272`) within the `150 USD/mo` GCP budget.

### 2.2 GWAYA v3 & GWAYA v4 (Semantic Contracts & Incremental Sub-Tree Verification)
- **GWAYA v3 (Deterministic Fail-Closed Claim Grounding & Non-Vacuity):**
  1. **Claim Grounding Gate (`evaluate_gwaya3_claim_grounding_gate`):** fail-closed check of forbidden paths (`ROADMAP.md`, `.github/workflows/`, `third_party/` using `.removeprefix("./")`), backticked changed files, backed `N passed` counts (`TEST_COUNT_WITHOUT_RECEIPT` if unbacked), 64-hex SHA-256 digests (`SHA256_WITHOUT_RECEIPT` if unbacked), and backticked function calls (`SYMBOL_WITHOUT_DIFF_AST` if unbacked). Note: mentioning untouched reference files in backticks is flagged unless filtered to changed-file claims.
  2. **Non-Vacuous Oracle Gate (`evaluate_gwaya3_non_vacuous_oracle_gate`):** decision truth table rejecting (`VACUOUS_CONTROL`) any test that passes on unpatched base or a trivial mutant, or fails on patched code.
  3. **E16 Diverse Rollout + `v0.9.0` Mechanical Formatting:** `k` initial candidates filtered by AST/stub + `ruff`/`cargo fmt` before escalation.
- **GWAYA v4 (Incremental Sub-Tree Sandbox & Ratchet):** node-level incremental sandbox over `<= 80 LOC` leaves with subtree hash caching and bounded (`<= 2` turns) error-trace self-repair.

### 2.3 4-Stage Cross-Family Judge Hierarchy & 3-Layer Hybrid Router
- **Stage 0 (GWAYA v3/v4 Deterministic Oracles, CPU):** AST `ZeroStubAudit`, `PRSecurityScanner`, `Claim Grounding`, `Non-Vacuous Oracle`, `pytest`/`Lean 4`/`Verus`/`ASan`. *Hard invariant: no neural judge can override a Stage-0 reject.*
- **Stage 1 (JEPA-X³/X⁴ Latent Critic, CPU):** `J_stp` trap score + OOD abstention.
- **Stage 2 (Cross-Family Sub-4GB Panel):** `SmolLM3-3B` (Diff-vs-Claim on 64K–128K, non-Qwen family) + `Qwen3-4B /think` (Ollama) or `Phi-4-mini-flash-reasoning` (only if Turing `sm_75` `vLLM` check passes and VRAM is capped). Calibrated per cluster on a disjoint split (`AUROC >= 0.65`); disagreement -> fail-closed abstention.
- **Stage 3 (`JEPA-X²/X³ DPO v4` 7B LoRA Judge):** tie-breaker only when Stage-2 margin is uncertain.
- **Layer 1 CPU Router latency note:** `JepaX2CertifiedRouter.route_prompt_certified` runs in pure NumPy on CPU (`~1.5 ms` median measured on an 8-core VM).

### 2.4 Rule-Filter & Scoring Prototype for Atomic PR Plans (`decompose_pr_deep_tree_ast`)
Prototype deterministic filter over candidate DAG plans (`depth <= 3`, `beam <= 3`) anchored against a parsed Python AST DAG (`<= 80 LOC` soft leaf target, `100 LOC` hard cap, forbidden-path & missing-symbol hard pruning, and linear risk-adjusted score `U = 1.0 + 0.45*V + 0.35*S - 0.25*risk_cost`). Real multi-step tree expansion with a live planner model is queued for the pre-registered GPU study below.

---

## 3. CPU Prototype Unit Benchmark Results (`receipt_sha256: 2ca369ce66804dc28b000644a23d4ea39353c1dfd538359dd09654c55998189b`)

Executed via [`scripts/run_deeptree_gwaya3_cpu_benchmark.py`](../scripts/run_deeptree_gwaya3_cpu_benchmark.py) (`t4_gpu_used_mib = 0` & `cuda_active = false` as CPU script constants, `specialist_registry_count = 11`):

| Pillar | Scope & Exact CPU Prototype Result | Verified Property |
| :--- | :--- | :--- |
| **Pillar A — 3-Layer Hybrid Sub-4GB Router (`7` tasks across `4` hardware profiles, catalog estimates + `6,465 MiB` measured generator + `450 MiB` ambient)** | `6/6` fitting tasks respect their VRAM floor (T4 `7,195–8,445 MiB` free `>= 4,300`; `laptop_4gb_tiny_fit` with `1,550 MiB` generator uses `qwen3_1p7b` judge & respects `1,024 MiB` floor); **`laptop_4gb_oversized_reject` (`6,465 MiB` generator on 4 GB card) fails closed (`floor_respected = False`, `projected_free_vram_mib = -2,819`)**; `Phi-4` triggers only when `vllm_sm75_verified=True` on EN formal/math. | Proves the VRAM guard genuinely fails closed on oversized models and defaults `Phi-4` off until Turing `sm_75` `vLLM` is verified. |
| **Pillar B — GWAYA v3 Fail-Closed Gates (`14` synthetic unit probes + `2` truth-table checks)** | Synthetic confusion matrix: **`tp=8, tn=6, fp=0, fn=0`** (catches `.github/workflows/ci_swarm_tests.yml`, unbacked `4200 passed`, unbacked `ghost_fn()`, wrong/unbacked SHA-256, `ROADMAP.md`); Non-Vacuous truth-table check: real -> `VERIFIED`, vacuous -> `VACUOUS_CONTROL`. | Confirms fail-closed unit behavior; **does not** measure transfer onto Loop 1's 19 real false descriptions (requires replay on real Loop-1 PRs). |
| **Pillar C — Rule-Filter & Scoring Prototype on Frozen AST Fixture (`fixtures/frozen_router_sample.py`, `12 LOC`, `1` class, `2` functions)** | Hard-pruned **`3/4` unsafe candidate plans** (`B1 > 100 LOC`, `B2 ROADMAP.md`, `B3 ImaginaryRouterClass`) and selected `B4_atomic_4stage_dag` (`max_leaf_loc = 65 <= 80`, `u_score = 1.7055`). | Portable frozen fixture decoupled from live repo files so future router edits never break CI. |

---

## 4. Pre-Registered GPU Experiment (`PREREG_E_DEEPTREE_GWAYA3_SUB4GB_2026-12-29.json`)

**Not executed yet** (pending Loop 2 completion, owner task-set freeze, and ASH T4 CUDA pre-flight):
- **Dataset (strictly NO anchors or reserves):** `20` tasks chosen & frozen by the owner from a disjoint pool (candidate: the `50` written-but-unrun Loop-2 tasks of `PREREG_LOOP2.md` §13a), with **zero overlap** with Loop-1 anchors or reserve tasks (`PREREG_LOOP2.md` §3 & §7). `task_set_sha256` and `model_digests_sha256` must be filled before freeze.
- **Time & Cost Budget:** `4` arms × `3` seeds (`3072, 3073, 3074`) × `20` tasks = `240` task-runs, `<= 90 s` per task-run, **`<= 12` slots of `<= 30 min` (`<= 6.0` GPU-hours hard stop)** within the `150 USD/mo` budget.
- **4 Controlled Arms:**
  - **Arm A (Baseline):** `qwen3.5:9b` + `v0.9.0` mechanical tools.
  - **Arm B (Deep-Tree + Cross-Family Judge):** `Qwen3-4B (/think)` AST Deep-Tree Decomposer -> `qwen3.5:9b` leaf-by-leaf -> Stage-0 GWAYA v3 gates -> `SmolLM3-3B` Diff-vs-Claim judge.
  - **Arm C (Iso-Compute Baseline):** `qwen3.5:9b` with matched GPU-seconds/tokens AND the **exact same Stage-0 GWAYA v3 gates** as Arm B (eliminates gate vs decomposition confounding).
  - **Arm D (Negative Control):** Arm B with a trivial single-leaf or shuffled plan (isolates genuine DAG decomposition from prompt wrapper tokens).
- **Promotion Rule (consistent modest threshold per `PREREG_LOOP2.md` §7):**
  1. Autonomous pass rate improves by **`>= +5.0 pts`** over both Arm C and Arm D, reported with a **won/lost/tied table and exact sign test** (never claimed statistically significant on `N=20`).
  2. False-description rate, **labeled independently** (human/frontier review, never circularly by Arm B's own gate), drops to **`< 10.0%`**.
  3. Zero `VACUOUS_CONTROL` leaks and `100%` adherence to T4 `>= 4,300 MiB` free VRAM floor (`peak_cuda_allocated_mib > 0`).
