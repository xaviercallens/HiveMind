# Architecture Dossier & CPU Pre-Registration: JEPA-X³ / JEPA-X⁴, GWAYA v3 / v4, 4-Stage Cross-Family Judges, 3-Layer Sub-4GB Router & Deep-Tree AST PR Decomposer

**Date:** `2026-12-26`  
**Role:** `agy` (Independent Verifier V2 — CPU-only `0 MiB` GPU, Solution-B GitHub PR Loop)  
**Target Repository:** `xaviercallens/HiveMind` (branched cleanly from `origin/main @ 0b7ca18`)  
**Executable CPU Prototype:** [`src/hivemind/jepa/deeptree_pr_decomposer_gwaya3.py`](../src/hivemind/jepa/deeptree_pr_decomposer_gwaya3.py) + [`scripts/run_deeptree_gwaya3_cpu_benchmark.py`](../scripts/run_deeptree_gwaya3_cpu_benchmark.py)  
**Sealed CPU Benchmark Receipt:** [`artifacts/experiments/E_DEEPTREE_GWAYA3_CPU_BENCHMARK_2026-12-26.json`](../artifacts/experiments/E_DEEPTREE_GWAYA3_CPU_BENCHMARK_2026-12-26.json) (`receipt_sha256`: `0ce2a05b04f5e7385fd6a32a1a25882c8623a9c51dae8d2000cf8748878934fa`, `t4_gpu_used_mib = 0`, `0.1362 s` CPU wall time)  
**Pre-Registration Manifest:** [`artifacts/experiments/PREREG_E_DEEPTREE_GWAYA3_SUB4GB_2026-12-29.json`](../artifacts/experiments/PREREG_E_DEEPTREE_GWAYA3_SUB4GB_2026-12-29.json)

> **Epistemic Discipline:** No GPU was used (`0 MiB` VRAM), no tier is promoted, and no weight edits were run. This dossier establishes the verified architecture, seals a deterministic CPU prototype for the deterministic layers (AST Deep-Tree pruning, GWAYA v3 Claim Grounding & Non-Vacuity gates, and 3-Layer Sub-4GB VRAM routing), and pre-registers an **iso-budget 3-arm GPU test** on the 20 Loop-1 anchors for execution only once Loop 2 and the ASH T4 CUDA pre-flight (`LL-42-e`) are complete.

---

## 1. Audited Sub-4GB Open-Weight Reasoning Models (Capabilities, Memory & Runtime Caveats)

All figures below were audited against primary model cards and papers (`arXiv:2507.06607`, Hugging Face model cards, and open tool-calling/long-context evaluations) under HiveMind's real hardware constraints (`T4 15.36 GiB` with `>= 4,300 MiB` free floor, `RTX 2070 8 GiB`, `4 GiB` strict laptop GPUs, and `32 GiB` unified-memory Mac):

| Model (`Q4_K_M`) | Params / Disk / Runtime 4K | License | Architecture & Context | Verified Strengths | Honest Caveats & Runtime Guard | HiveMind Role |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **`microsoft/Phi-4-mini-flash-reasoning`** | `3.8B` / `~2.7 GiB` / `~3.8 GiB` | MIT | **SambaY** (`Mamba SSM + GMU + SWA + 1` global Diff-Attn, 64K, `arXiv:2507.06607`) | Near-linear latency to 32K, up to `10x` throughput on `vLLM`; `92.45%` Math500, `52.29%` AIME24, `45.08%` GPQA Diamond. | **Not universal Ollama GGUF** (requires `vLLM`/custom HF runtime); **English math-focused** (distilled from DeepSeek-R1 math); weaker tool restraint (`0.780`). | **Gated EN math/formal Deep-Tree reasoner** (`lean4`, `physics`, `quantum`) strictly when `vLLM` is available. |
| **`Qwen/Qwen3-4B`** | `4.0B` / `~2.66 GiB` / `~3.4 GiB` | Apache 2.0 | GQA Transformer, 32K, native **`/think` vs `/no_think`** toggle | Strongest bilingual **FR/EN** general reasoning & instruction following under 4 GB; native Ollama/`llama.cpp`. | Swells to `~3.4–3.9 GiB` with 4K–8K KV cache -> spills on strict `4 GiB` GPUs unless dropped to `Q3_K_M` or `Qwen3-1.7B`. | **Default Deep-Tree PR Planner** (bilingual FR/EN, Ollama native). |
| **`HuggingFaceTB/SmolLM3-3B`** | `3.08B` / `~2.05 GiB` / `~2.65 GiB` | Apache 2.0 | GQA + **`NoPE 3:1`**, 64K trained (`128K` YaRN), 100% open data (11.2T + APO) | Beats `Qwen3-4B-Base` on long-context **RULER 64K (`67.85` vs `60.29`) & 128K (`61.03` vs `47.23`)**; 6 languages (incl. FR); **distinct architecture family from Qwen**. | Slightly behind `Phi-4-flash` / `Qwen3-4B` on competition math. | **Cross-Family Diff-vs-Claim Judge** (breaks Qwen-judging-Qwen collusion on full diffs). |
| **`Qwen/Qwen3-1.7B`** | `1.7B` / `~1.13 GiB` / `~1.55 GiB` | Apache 2.0 | Compact GQA Transformer, 32K, Ollama native | Top sub-4B tool-calling & restraint (`0.960` Agent Score, `1.000` Restraint over 20 runs); leaves `~2.5 GiB` headroom on 4 GB devices. | Insufficient alone for multi-file complex diffs. | **JSON-Strict Micro-Router** (co-resident with `qwen3.5:9b` on T4: `7,750 MiB` total -> `7,610 MiB` free `>> 4,300 MiB`!). |
| **`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`** | `1.5B` / `~1.12 GiB` / `~1.50 GiB` | MIT | Qwen2.5-1.5B distill | Lightweight baseline. | Superseded (`84.50%` Math500, `29.58%` AIME24). | **Historical negative baseline only** (not promoted to production). |

---

## 2. System Evolution: JEPA-X³ -> JEPA-X⁴ & GWAYA v3 -> GWAYA v4

### 2.1 JEPA-X³ & JEPA-X⁴ (Representation Core, Critic & Tree Value Function — Never Standalone Generator)
- **JEPA-X³ (Good-View Invariants + Stable Latent Critic):**
  1. **Oracle-verified positive pairs (`arXiv:2610.39302`)** on a weighted non-degenerate co-occurrence graph (`arXiv:2611.16182`) replacing surface token corruption.
  2. **2-Stage Freeze + Deterministic `VICReg` + Latent `[MASK]` inside `ker(V_0)`** (`arXiv:2602.17162v4`), mechanically validated on CPU in `V2` (`0.0` early drift, `RankMe = 24.67 > 20`, `||Delta W V_0^T||_F = 1.17e-10 < 1e-6`).
  3. **Gated ablations:** `SADL` (`arXiv:2611.21596`) strictly at `B >= 64`/GradCache (`E-SADL-01`, per CPU `V1` mixed finding at `B=32`); `SGDM (0.9)` strictly as a 3-seed Rust-B ablation (`V3`).
  4. **Orthogonal Cross-Specialist Alignment ($Q \in O(k)$)** over `TSV-M` in `jepa_x2_router.py`, feeding a compact `100M–300M` INT8 CPU latent critic (`0 MiB` GPU, `< 5 ms`).
- **JEPA-X⁴ (Latent World-Model Planner & Distance-to-Green Value Head):**
  1. **Tree Value Function $V_\phi(z_{\text{state}}, z_{\text{goal}})$:** trained on real Loop 1+2 and Lean 4 trajectories to score partial PR states before running expensive test/generation steps.
  2. **`INTACT + Guarded-A-CBF` control branch** (validated `12/12` safe at `1.326 ms/step` CPU in `V4`; `INTACT-Zero` excluded as `UNVERIFIED_DEMO`).
  3. **Memory Compression Stack:** `3x` terminal KV sharing (`E7b-1`) + `E8`/`Golay-G24 Leech` compression (`PR #1272`) within the `150 USD/mo` GCP budget.

### 2.2 GWAYA v3 & GWAYA v4 (Semantic Contracts & Incremental Sub-Tree Verification)
- **GWAYA v3 (Deterministic Non-Vacuity & Claim Grounding):**
  1. **Claim Grounding Gate (`evaluate_gwaya3_claim_grounding_gate`):** mechanically checks every backticked repo path, `N passed` count, 64-hex SHA-256 digest, and function call in the PR description against the real diff and receipts — directly attacking Loop 1's **`19/99` (`19.2%`) false descriptions**.
  2. **Non-Vacuous Oracle Gate (`evaluate_gwaya3_non_vacuous_oracle_gate`):** fails closed (`VACUOUS_CONTROL`) if a new test passes on the unpatched base or a trivial mutant — eliminating Loop 1's **`LM-T01`** failure mode.
  3. **E16 Diverse Rollout + `v0.9.0` Mechanical Formatting:** `k` initial candidates filtered by AST/stub + `ruff`/`cargo fmt` (`0` GPU) before any escalation.
- **GWAYA v4 (Incremental Sub-Tree Sandbox & Ratchet):**
  1. **Node-level incremental sandbox:** verifies each leaf of the Deep-Tree PR DAG (`<= 80 LOC`) with subtree hash caching, committing verified intermediate states as a ratchet.
  2. **Bounded error-trace self-repair (`<= 2` turns)** + selective RFT on failed leaves only (keeping looped RL gradients `GWAYA #20` behind preregistered GPU verification).

### 2.3 4-Stage Cross-Family Judge Hierarchy & 3-Layer Hybrid Router
- **Stage 0 (GWAYA v3/v4 Deterministic Oracles, `0 MiB` GPU):** AST `ZeroStubAudit`, `PRSecurityScanner`, `Claim Grounding`, `Non-Vacuous Oracle`, `pytest`/`Lean 4`/`Verus`/`ASan`. *Hard invariant: no neural judge can override a Stage-0 reject.*
- **Stage 1 (JEPA-X³/X⁴ Latent Critic, `0 MiB` GPU, `< 5 ms` CPU):** `J_stp` trap score + OOD abstention.
- **Stage 2 (Cross-Family Sub-4GB Panel, co-resident on T4 `<= 6.5 GiB`):** `SmolLM3-3B` (Diff-vs-Claim on 64K–128K context, non-Qwen family) + `Phi-4-mini-flash-reasoning` (`vLLM` math/formal) or `Qwen3-4B /think` (Ollama). Calibrated per cluster (`AUROC >= 0.65`, lower 95% CI `> 0.55`); disagreement -> fail-closed abstention to Stage 3 / V2 review.
- **Stage 3 (`JEPA-X²/X³ DPO v4` 7B LoRA Judge, `~7 GiB`):** tie-breaker only when Stage-2 margin is uncertain.

### 2.4 Bounded Deep-Tree AST PR Decomposer (`depth <= 3`, `beam <= 3`)
1. **Static AST DAG (`0 MiB` GPU):** parses existing Python files via `ast.parse` into exact class/function/import profiles so planners cannot hallucinate file paths or symbols.
2. **4-Stage Atomic Template (`<= 80 LOC` per leaf):** `Contract -> Atomic Implementation -> Non-Vacuous Tests -> Grounded Docs`.
3. **Fail-Closed Hard Pruning + PUCT/Beam Scoring:**
   $$U(s, a) = 1.0 \cdot \mathbb{I}[\text{GWAYA-0}] + 0.45\,V_{\text{JEPA-X}^4} + 0.35\,S_{\text{micro-judge}} - 0.25\,C_{\text{risk}}(\text{LOC}, \text{blast\_radius})$$
   Immediately prunes branches touching forbidden paths (`ROADMAP.md`, `.github/workflows/`, `third_party/`), exceeding `100 LOC`, referencing missing AST symbols, or violating topological dependencies.

---

## 3. Sealed CPU Prototype Benchmark Results (`0 MiB` GPU)

Executed verbatim via [`scripts/run_deeptree_gwaya3_cpu_benchmark.py`](../scripts/run_deeptree_gwaya3_cpu_benchmark.py) (`0.1362 s` CPU wall time, `t4_gpu_used_mib = 0`, `specialist_registry_count = 11`, `receipt_sha256 = 0ce2a05b04f5e7385fd6a32a1a25882c8623a9c51dae8d2000cf8748878934fa`):

| Pillar | Exact Measured CPU Result | Verified Invariant |
| :--- | :--- | :--- |
| **Pillar A — 3-Layer Hybrid Sub-4GB Router (`6` tasks × `4` hardware profiles)** | `simple_fast_path` (T4) -> `none_fast_path` (`/no_think`, `7,610 MiB` free); `fr_multi_pr` (T4 FR) -> `qwen3_4b` (`/think`, `smollm3_3b` judge, `7,610 MiB` free); `en_lean_formal` (T4 EN `vLLM`) -> `phi4_mini_flash_reasoning` (`7,610 MiB` free); `quantum_pr` (RTX 2070) -> `phi4_mini_flash_reasoning` (`1,742 MiB` free); `laptop_4gb_bio` (4 GB strict) -> `qwen3_1p7b` (`1,024 MiB` free); `mac_32gb_sec` -> `qwen3_4b` (`25,018 MiB` free). | **`6/6` VRAM floors respected (`100%`)**; `Phi-4-mini-flash-reasoning` strictly gated to `vLLM` + EN math/formal; T4 always `>= 7,610 MiB` free (`>> 4,300 MiB` floor). |
| **Pillar B — GWAYA v3 Claim Grounding & Non-Vacuous Oracle Gates (`12` PR cases + `2` oracle checks)** | Claim Grounding confusion matrix: **`tp=6, tn=6, fp=0, fn=0`** (`precision = 1.0`, `recall = 1.0`, **`false_accept_rate = 0.0%`**); Non-Vacuous Oracle: real regression test -> **`VERIFIED`**, `LM-T01` vacuous negative control -> **`VACUOUS_CONTROL`**. | Deterministically blocks invented files, inflated `N passed`, mismatched/unbacked SHA-256s, hallucinated symbols, forbidden `ROADMAP.md` touches, and `LM-T01`-style vacuous tests at `0 MiB` GPU. |
| **Pillar C — Deep-Tree AST PR Decomposer (real `jepa_x2_router.py`: `839 LOC`, `4` classes, `27` functions)** | Hard-pruned **`3/4` unsafe branches** (`B1 > 100 LOC` monolith, `B2 ROADMAP.md` touch, `B3 ImaginaryRouterClass` hallucinated symbol); selected **`B4_atomic_4stage_dag`** (`max_leaf_loc = 65 <= 80`, `u_score = 1.7055`, `plan_tree_sha256 = 09108b4b72f12636c596c9008aa14bf75fd30eb504590ceaf488b78e04945d71`). | Proves AST-anchored DAG decomposition eliminates `> 100 LOC`, forbidden-path, and unanchored-symbol branches before any generator token is spent. |

---

## 4. Pre-Registered GPU Experiment (`PREREG_E_DEEPTREE_GWAYA3_SUB4GB_2026-12-29.json`)

**Not executed yet** (queued behind Loop 2 and ASH T4 CUDA pre-flight `LL-42-e`):
- **Dataset:** The `20` frozen Loop-1 anchor tasks (strictly disjoint from Loop-2 training/calibration pools).
- **3 Iso-Budget Arms (3 seeds `3072, 3073, 3074`):**
  - **Arm A (Baseline):** `qwen3.5:9b` single-shot + `v0.9.0` mechanical tools.
  - **Arm B (Deep-Tree + Cross-Family Judge):** `Qwen3-4B (/think)` AST Deep-Tree Decomposer (`<= 80 LOC` leaves) -> `qwen3.5:9b` leaf-by-leaf execution -> GWAYA v3 deterministic gates -> `SmolLM3-3B` Diff-vs-Claim judge (plus optional `Phi-4-mini-flash-reasoning` arm on EN formal/math subset under `vLLM`).
  - **Arm C (Iso-Budget Negative Control):** `qwen3.5:9b` alone given the **exact same total GPU-seconds and token budget** as Arm B (isolates structural tree-decomposition gain from extra compute).
- **Promotion Gate (all required):**
  1. Autonomous open-weight pass rate on the `20` anchors improves by **`>= +5 pts`** over both Arm A and Arm C (paired bootstrap 95% CI excluding zero).
  2. False-description rate drops from Loop 1's `19.2%` to **`< 10.0%`**.
  3. Zero `VACUOUS_CONTROL` leaks and `100%` adherence to T4 `>= 4,300 MiB` free VRAM floor (`peak_vram_mib > 0` verified via real CUDA receipt).
