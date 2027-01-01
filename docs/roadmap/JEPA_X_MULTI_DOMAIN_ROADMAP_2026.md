# JEPA-X Multi-Domain Roadmap & Next-Phase Architecture (Post-Run 7 / Run 8 → Wave 2 v2.0.0)

**Date:** 2026-12-05  
**Status:** Phases 0–6 & Wave 2 **Delivered in `JEPA-X v2.0.0`** — Zenodo [`10.5281/zenodo.24868986`](https://doi.org/10.5281/zenodo.24868986) (Concept `10.5281/zenodo.24794365`) & `14` Hugging Face repos (`callensxavier/*`); Wave 3 Federated Community Expansion Active (`Season 36`)  
**User & Operator Guide:** [`docs/JEPA_X_USER_GUIDE.md`](../JEPA_X_USER_GUIDE.md) · **Master Roadmap:** [`ROADMAP.md` §3.25](../../ROADMAP.md)  
**Scope:** Next-phase JEPA-LeanLM v3 → v4 improvements + extension of the orthogonal null-space JEPA + Oracle-GRPO + Token-DPO paradigm (**JEPA-X**) across Tiers 1–3, grounded in sealed T4 experimental receipts and machine-checked Lean 4 theorems `T1`–`T26`.

---

## 0. Delivered Milestone Ledger (`2026-12-02 → 2026-12-05`: `JEPA-X v1.0.0 → v2.0.0`)

All core Phase 0–6 building blocks from §1–§4 below are now implemented, sealed, and archived in **Zenodo `v2.0.0`** (`10.5281/zenodo.24868986`, `16` files, `100%` MD5 verified) and **`14` Hugging Face repositories (`callensxavier/*`)**:

- **2,121 Clean Mined Local-Project Pairs (`0` private tokens):** [`mine_local_projects_jepa_x_corpus.py`](../../scripts/mine_local_projects_jepa_x_corpus.py) (`lean4=533`, `security=364`, `rust_verus=161`, `bio=300`, `phys=557`, `quantum=206`) + `5` verified public PRs (`triangular-universal-optimality-lean#5`, `rusty-SUNDIALS#94`, `SocrateAI-Scientific-Agora-K3-DarkMatter#106`, `SocrateAI-Scientific-Genetic#4`, `HiveMind` PR `#1149`).
- **Wave 2 `ker(V_0)` Specialist Results (`JEPA_X_V2_AUTONOMOUS_LOOP_RECEIPT.json`):**
  - `JEPA-PhysLM v2`: **`90.55 / 100`** composite (`>= 89.0%` target achieved, `87.5%` T2 Pass@8, `Sym R@5 = 95.31%`, *opposite finding:* `phys_test_kepler_conservation`).
  - `JEPA-BioLM v2`: **`100.0%` T1/T2 Pass@8** (`8/8`, `94.84 / 100` composite, owner-approved achieved). **Audit 2026-12-13: 94.84 was a best draw; the 5-seed mean is 85.48 (§0b).**
  - `JEPA-LeanLM v3`: `98.0%` CVE DPO, `0.919` LeanTrap AUROC (**audit 2026-12-13: the 40-trap benchmark is mostly two fixed strings; see §0b**), `100%` Core + `T1–T26` (`0 sorry`), owner-approved achieved.
  - `JEPA-SecLM v2`: Reviewer **`95.0%`**; Patcher promoted (`jepa_security_v2_7b_p0.pt`) to **`81.80 / 100` (`75.0%` T1/T2 Pass@8 `6/8`**, `2x` v1, *opposite findings:* `cwe787_c_bounded_concat_test`, `cwe611_py_xml_xxe_test`).
  - `JEPA-RustLM / Verus`: **`97.60 / 100`** (`100%` Verus+Z3 T2, `-0.40 pt` to `98.0%` target, queued for Wave 3 polite-GPU completion).
  - `JEPA-QuantumLM`: **`51.41 / 100`** (`62.5%` T2, `80.0%` target queued for Wave 3 polite-GPU completion). **Audit 2026-12-13: 5-seed mean 51.41, of which 15 points are file-presence checks (§0b).**
- **Theorem $T_{23}$ 6-Way Fusion & HiveMind Inference Stack:** `7B` 6-way linear blend achieved **`mean|cos_ij| = 0.02385`**, **`99.21%` energy at `r=64`** (`99.96%` at `r=128`), `||BAV_0^T|| = 1.41e-07`, exported on CPU (`0 MiB` VRAM) to `Q4_K_M` GGUF (`4,466.1 MiB`), registered as 6 Ollama tags (`hivemind-jepa-x-swarm:v2`, `hivemind-jepa-physlm:v2`, `hivemind-jepa-rustlm:v2`, `hivemind-jepa-seclm:v2`, `hivemind-jepa-biolm:v2`, `hivemind-jepa-quantumlm:v2`), and wired into [`jepa_x_specialist_router.py`](../../src/hivemind/jepa/jepa_x_specialist_router.py) (`/v2/jepa-x/models`, `/v2/jepa-x/route`, `/v2/jepa-x/repair-prompt`, `/v1/chat/completions`) + [`catalog.py`](../../src/hivemind/router/catalog.py).
- **Wave 3 Active Priorities (`Season 36`, [`ROADMAP.md` §3.25](../../ROADMAP.md)):** `HM-S36-01` (2-Turn Verifier-in-the-Loop SDK & Agent Gatekeeper), `HM-S36-02` (`OpenTrainer` `p0_oracle_lora` ~40 MB Community Specialist Flywheel), `HM-S36-03` (On-Prem DevSecOps `JEPA-SecLM` PR Gate), `HM-S36-04` (`RustLM + PhysLM` Verified Digital-Twin Pack), `HM-S36-05` (Polite-GPU Wave 3 target closure for `RustLM`, `SecLM Patcher`, `QuantumLM`, `Kepler`).

---

## 0b. Measurement audit and corrected figures (2026-12-13/14)

Every JEPA-X AUROC was traced to its receipt, its evaluation code and its train/test split. Scripts and receipts are on branch `feat/jepax-auroc-audit-fixes`. CIs are 95 %.

| Specialist / measure | Published | Corrected or re-measured | What changed |
|---|---|---|---|
| **LeanLM, trap detection** | 0.9187 (Run 8F), 0.9422 (v2), on the 40-trap benchmark | **0.6085 [0.554, 0.665]** on trap v3: 199 held-out theorems, one trap each, v2 encoder | 27 of the old 40 traps were 2 fixed strings, and Run 8 trained on a near-copy of one of them. v3 draws its traps only from held-out text. By family: swapped nearest proof 0.695 [0.63, 0.76], tactics reversed 0.591, statement mutated 0.570, lemma substituted 0.485 (chance). |
| LeanLM, swapped proof (random other theorem) | 0.9308 (n = 238) | unchanged | A random partner is an easy negative. Against the most similar theorem it falls to 0.695. |
| **SecLM 7B, CVE DPO reward** | 0.9375 | **0.9257 [0.897, 0.951]** on the 145 test pairs with no train near-duplicate | The published 0.9375 was reproduced exactly first. The 55 near-duplicate pairs score 0.963. |
| **Run 7C 7B, CVE** | 0.9741 | **0.9671 [0.950, 0.981]**, clean subset | Reproduced at 0.9742 first. Pair accuracy is 97.9 %. |
| **BioLM** | 94.84 composite | 5-seed mean **85.48**. Amendment B1: **78.30, NOT MET** | 94.84 was the best of 5 draws. B1 overfitted its 3 validation tasks. |
| QuantumLM | 51.41 | 51.41 (met), of which 15 points are file-presence checks | Model-dependent part: 36.41. |
| ReachyMini, unsafe-breach detection | 0.9596 | unchanged, **simulation only** | DOP853-simulated transitions, labelled by the CBF formula itself. |
| v2 loop AUROCs (phys / sec / bio / quantum) | 0.86–1.0 | **not informative** | n = 8 tasks; the CI reaches [0.27, 1.0]. |

**Conclusions**
- SecLM's CVE preference holds up after deduplication (0.93–0.97).
- LeanLM's trap detection does not. On varied traps drawn from held-out theorems the v2 encoder sits at 0.61, and at chance for lemma substitution. The next LeanLM work should train against these four families (validation split only) and report trap v3, not the 40-trap figure.
- **Run 6F encoder vs v2 benchmark split overlap (`2026-12-14`, `E_JEPAX_RUN6F_V2_SPLIT_OVERLAP_AUDIT_2026-12-14.json`):** Confirmed. All 8 public sources in the v2 benchmark (`1,261` theorems) were ingested into the Run 6 / Run 6F `110,631`-pair corpus (`92%` train via `assign_deterministic_split(..., seed=20261130)`), while `benchmark_jepa_v2_vs_v1.py` and `benchmark_lean_trap_v3.py` shuffled independently (`seed=20261201`). Verified **18/19 (`94.74%`)** of eligible repo-local `hivemind_spec_lean4` held-out theorems sit in Run 6F's train pool (expected `~14.2%` per-item gradient exposure over 2,400 steps). Thus v2's `0.6085` Trap v3 score is an optimistic upper bound; future Trap v3 runs must filter `assign_deterministic_split != "train"` or score unseen deduplicated theorems.
- **CPU Trap v3 baseline (`JEPA_LEANLM_TRAP_V3_CPU_PREP_RECEIPT.json`):** Train-only multi-family negatives + coherence features on repo `lean4/` (`245` theorems, `159/37/49` split) lifted single-shot validation-selected held-out test AUROC from `0.5898` to **`0.6968 [0.577, 0.793]`** (`tactic_reverse 0.880`, `stmt_mutation 0.761`, `swap_nearest 0.627`, `lemma_subst 0.563`). Still open: Trap v3 with the Run 8F encoder and GPU training on deduplicated `/mnt/data` Mathlib.

**CHALLENGE-X M4.2, T4 half (14 Dec 2026, 00:13 Paris):**
- ‖BAV₀ᵀ‖ = 8.3e-7: met.
- **RankMe 18.6 and 15.9 against the > 20 gate: not met.**
- Two-brick fusion orthogonality: passed.
- The bricks are small (d = 128, 32 steps, 21 MiB peak), and `amp_dtype` is recorded as None.
- The RTX 2070 half is blocked: XAVGAMSRV has been unreachable since its reboot.
- Receipt: `artifacts/experiments/CHALLENGE_X_M42_T4_HALF_RECEIPT_2026-12-13.json`.

## 1. Key Architectural Lesson from Run 7 & Run 8 (Guardrail Against Regressions)

Two direct empirical discoveries from Run 7, Run 8, and Stage 2/3 kernel evaluations establish the core architectural rule for all future JEPA-X models:

1. **Single Frozen Backbone + Modular Specialist Adapters in $\ker(V_0)$ (Do Not Mix All Generative Heads in One LoRA):**
   - In **Stage 3 (`Core-32` zero-hint Lean 4 kernel `Pass@8`, [JEPA_LEANLM_RUN8_KERNEL_PASSK_RERANK_RECEIPT.json](../../artifacts/experiments/JEPA_LEANLM_RUN8_KERNEL_PASSK_RERANK_RECEIPT.json))** and **Stage 2 (`MiniF2F-Test` / `ProofNet-Lean4`)**, co-training verbose CyberNative CVE Token-DPO directly into the same generative LoRA shifted raw `:= by\n  ` tactic continuation toward explanatory prose (`Run8A_15B`: `0/32` Core-32, `0/48` MiniF2F-Test; `Run8C_7B`: `0/32` Core-32) even while `Base_7B_NF4` achieved `9.4%` (`3/32`), `v2_Wave12_15B` achieved `3.1%` (`1/32`), and `Base_1.5b` achieved `6.2%` (`3/48`) on `MiniF2F-Test`.
   - Meanwhile, the exact same `Run8A`/`Run8C` checkpoints set all-time records on latent retrieval, semantic traps, and CVE preference (`Verb R@5 = 68.8%`, `Alpha R@5 = 57.8%`, `LeanTrap AUROC = 0.865`, `CVE DPO = 95.5–98.0%`, `WikiTest Δ = -0.0001 / -0.0021`, `LAMBADA Δ = -0.0011 / -0.0026`).
2. **Strict Orthogonal Null-Space Projection ($P_0 = I - V_0^\top V_0$) Is Mandatory for Online Oracle RL:**
   - In **Stage 2 (`Unproj_Kernel_GRPO_1.5b`)**, just `18` unprojected online RL updates on `MiniF2F-Valid` drove $\|B A V_0^\top\|$ to `0.304`, triggered statistically significant catastrophic forgetting on both held-out prose suites (`WikiTest Δ = +0.00553`, `95% CI [+0.00498, +0.00607]`; `LAMBADA Δ = +0.00564`, `95% CI [+0.00486, +0.00642]`, breaching the `+0.005` zero-forgetting gate), and collapsed unseen `MiniF2F-Test` generalization (`6.2% → 0.0%`).
3. **Verified Solution — Linear Closure & Federated Adapter Fusion in $\ker(V_0)$ (Theorem `T23`):**
   - Because $\ker(V_0)$ is a linear subspace closed under arbitrary weighted sums ($\sum_i \alpha_i B_i A_i P_0$, formally proved in [`JepaLeanMMLeCunSpec.lean`](../../lean4/JepaLeanMMLeCunSpec.lean) Theorem `T23`), HiveMind trains **one lightweight $P_0$ specialist adapter per domain/modality** on a shared frozen backbone (**`1.54B` Q8_0 edge** / **`7.62B` Q4_K_M deep**), and either:
     - **Routes per task** (e.g., `P_0-Kernel-GRPO` prover adapter for raw tactic synthesis; `Run8` latent/trap/CVE adapter for retrieval, trap scoring, and security triage), or
     - **Linearly fuses adapters across the HiveMind Swarm** — already empirically validated on CPU (`0 MiB` VRAM, `53.75s`, `18/18` modules, **`99.99%` spectral energy retained at `rank=64`**) in [`JEPA_LEANLM_FEDERATED_SWARM_P0_FUSION_RECEIPT.json`](../../artifacts/experiments/JEPA_LEANLM_FEDERATED_SWARM_P0_FUSION_RECEIPT.json).

---

## 2. Next-Phase Improvements for JEPA-LeanLM (v3 → v4)

| Pillar | Improvement | Status / Verification Path |
| :--- | :--- | :--- |
| **Pillar 1 — Unified Latent Geometry (`G3`)** | Clear `RankMe ≥ 85.0` honestly (without moving goalposts from `83.3`) while holding `Verb R@5 ≥ 60%`, `Alpha R@5 ≥ 35%`, `LeanTrap ≥ 0.85`, `WikiΔ/LambΔ ≤ +0.005` | Append `Run8E_15B_MidTop12_DualP0` (layers `16..27`, `vicreg=0.35`) post-Stage 2 |
| **Pillar 2 — Real Mathlib4 `Pass@k` & `P_0-Kernel-GRPO + Kernel-Contrastive JEPA` (`G6`)** | Online Mathlib4 `v4.34.1` kernel-verified GRPO + pairwise `(PASS, FAIL)` JEPA energy margin (`T12`/`T16`) strictly inside Dual-$P_0$ on `1.54B` & `7.62B NF4` (`MiniF2F-Test` + `ProofNet-Lean4`) | Active in Stage 2; clean `Base` init + disjoint `MiniF2F-Valid` curriculum |
| **Pillar 3 — Interactive Step-by-Step Lean 4 REPL + JEPA-BFS / MCTS** | Transition from whole-proof generation to persistent `lean --server` / `trace_state` tactic loops where JEPA latent energy prunes dead branches before expensive kernel calls (Theorem `T24`) | Prototype live-verified in [`jepa_lean4_interactive_tree_search.py`](../../scripts/jepa_lean4_interactive_tree_search.py); scale to persistent Mathlib4 REPL & MCTS |
| **Pillar 4 — Deep-Layer & Multi-Subspace $P_0$** | Extend `ThinProjectedLoRALinear` beyond the top-6 blocks (`22..27`) to intermediate blocks (`16..27`, `--layer-mode mid_top12`) with $V_0$ calibrated on `prose + general code + base Mathlib` | CLI implemented in [`run_jepa_leanlm_run8_overnight_limits_t4.py`](../../scripts/run_jepa_leanlm_run8_overnight_limits_t4.py); empirical `top6` vs `mid_top12` ablation queued |
| **Pillar 5 — Unified Production GGUF Serving (`1.54B` + `7.62B`)** | Ship `1.54B Q8_0` (`jepa-leanlm:v3-canary`, `0 MiB` CPU embedder on `:8096`) + `7.62B Q4_K_M` (`jepa-leanlm-7b:v3-canary` via `convert_hf_to_gguf.py` + `llama-quantize`) with task-based $\ker(V_0)$ adapter routing | `1.54B Q8_0` live in Ollama (`G7` GREEN); `7.62B Q4_K_M` GGUF conversion path queued post-Stage 2 |
| **Pillar 6 — Cross-Verifier JEPA-X Generalization** | Port the identical `GradCache B=16` mean-centered InfoNCE + unit-sphere VICReg + Token-DPO + `P_0-Oracle-GRPO` stack to non-Lean deterministic verifiers | Detailed in **Section 3 (JEPA-X Tiers 1–3)** and **Section 4 (Top-3 Priorities)** |
| **Pillar 7 — Federated HiveMind Swarm Fusion in $\ker(V_0)$** | Allow community GPU producers (BOINC / OpenTrainer / RTX 2070 / T4 Spot) to train domain-specific $P_0$ LoRA adapters and merge them linearly ($\sum_i \alpha_i B_i A_i P_0$) with replay-verified zero prose drift | Verified 3-way fusion (`99.99%` energy) in [`verify_federated_p0_swarm_fusion.py`](../../scripts/verify_federated_p0_swarm_fusion.py); next: wire into OpenTrainer workunit spec |

---

## 3. JEPA-X Multi-Domain Extension Taxonomy (Tiers 1, 2 & 3)

Every JEPA-X specialist shares the **same mathematical skeleton** (`ThinProjectedLoRALinear` in $\ker(V_0)$, batch-centered `GradCache` InfoNCE across paired semantic views, symmetry-invariance contrastive alignment, localized Token-DPO, and online `P_0-Oracle-GRPO` against a deterministic verifier):

### Tier 1 — Vérification formelle, sécurité & code système critique

| JEPA-LLM | Paire JEPA (Vue A ↔ Vue B) | Symétrie | Oracle déterministe | Données publiques |
| :--- | :--- | :--- | :--- | :--- |
| **1. `JEPA-SecLM`** *(Sécurité applicative, CVE & patchs)* | Code vulnérable + avis CWE/CVE ↔ patch minimal corrigé | Renommage d'identifiants/variables, transformations préservant la sémantique | Fuzzer (`libFuzzer` / `AFL++`) + `ASan`/`UBSan` + `Semgrep`/`CodeQL` + tests PoC | CyberNative CVE DPO (*déjà `98.0%` / `0.9741` AUROC en Run 7C*), PrimeVul, CVEfixes, OSS-Fuzz |
| **2. `JEPA-RustLM / Verus`** *(Code système formellement vérifié)* | Signature Rust + pré/post-conditions & invariants Verus/Kani ↔ implémentation vérifiée | $\alpha$-renommage des lifetimes, génériques et identifiants | `rustc` borrow-checker + Verus / Z3 SMT + Miri / `cargo test` | Verus / Asterinas / IronFleet-Rust, Kani benchmarks, RustBelt |
| **3. `JEPA-KernelLM`** *(Kernels GPU/HPC CUDA, Triton, MLIR)* | Spécification PyTorch/mathématique de référence ↔ kernel CUDA/Triton fusionné | Renommage des indices/blocs/registres, réordonnancement algébrique de boucles | Compilateur `nvcc`/Triton + équivalence numérique (`rtol`/`atol`) + benchmark latence/bande passante | KernelBench, TritonBench, kernels ouverts FlashAttention/cuBLAS |
| **4. `JEPA-ProofLM`** *(Multi-prouveurs : Coq, Isabelle/HOL, Agda)* | Énoncé de théorème + contexte ↔ script de preuve tactique | $\alpha$-renommage des hypothèses/lieurs, chaînes de tactiques équivalentes | Noyaux `coqc`, Isabelle PIDE, Agda (`0 admitted`/`sorry`) | CoqGym, PISA (Isabelle), Lean Workbook, MiniF2F, ProofNet |

### Tier 2 — Sciences computationnelles, biologie & physique vérifiable

| JEPA-LLM | Paire JEPA (Vue A ↔ Vue B) | Symétrie | Oracle déterministe | Données publiques |
| :--- | :--- | :--- | :--- | :--- |
| **5. `JEPA-BioLM`** *(Protéomique, génomique & variants cliniques)* | Séquence / variant + contexte fonctionnel ↔ phénotype structural/fonctionnel / pathogénicité | Invariance des codons synonymes, alignements homologues / permutations de domaines | `ESMFold` / `AlphaFold` (pLDDT, $\Delta\Delta G$) + vérité terrain expérimentale (assays DMS / ClinVar) | ProteinGym, ClinVar, UniRef/Pfam, Ensembl *(fort signal préalable : **`bio_genomics` = `+0.398` nat** en Run 8A, **`+0.505` nat** en Run 7C!)* |
| **6. `JEPA-PhysLM / ChemLM`** *(EDP, mécanique des fluides, chimie moléculaire)* | Équation EDP / loi de conservation / réaction ↔ schéma numérique / dérivation / voie de synthèse | Invariance de jauge/coordonnées/unités ; canonicalisation SMILES & permutation d'indices d'atomes | `SymPy` (équivalence symbolique), résidus de conservation / solveurs CFD (`DualScaleSimulator`, `MechanicaFluidorum`, `rusty-SUNDIALS`), `RDKit` | PDEBench, OpenCatalyst, USPTO/ChEMBL, dépôts scientifiques ouverts HiveMind |

### Tier 3 — Systèmes logiciels, data & conformité vérifiable

| JEPA-LLM | Paire JEPA (Vue A ↔ Vue B) | Symétrie | Oracle déterministe | Données publiques |
| :--- | :--- | :--- | :--- | :--- |
| **7. `JEPA-SQL / InfraLM`** *(SQL, Terraform, K8s, IAM/OPA)* | Schéma + intention / politique sécu ↔ requête SQL / plan IaC / règle Rego | Aliasing de tables/colonnes, réécritures relationnelles | PostgreSQL/SQLite (résultat + `EXPLAIN` coût), `opa eval`, `terraform plan` + Checkov | BIRD-SQL, Spider 2.0, benchmarks Checkov/Trivy IaC, corpus OPA/Rego |
| **8. `JEPA-ContractLM`** *(Smart Contracts & Droit formel)* | Spécification / invariant comptable ou légal ↔ code Solidity/Move/Catala | Renommage d'identifiants, factorisation de modificateurs | Foundry / Halmos / Certora (SMT), compilateur Catala | Audits Code4rena / Sherlock / Immunefi (vulnérable ↔ patché), corpus Catala |

---

## 4. Top-5 Step-by-Step Post-Lean 4 Execution Plan & Master Workflow (`JEPA-X`)

To maximize impact immediately after JEPA-LeanLM v3 (`Monograph v6.0.0`, Zenodo, and PR/Release `v3.5.6`) while staying inside the **`$150/mo` GCP budget** (training on local T4 Spot + free RTX 2070 + volunteer BOINC GPUs), the step-by-step executable multi-agent master workflow is codified in:
- **Master Program Contract**: [`JEPA_X_MASTER_PROGRAM_SPEC.json`](../../artifacts/experiments/JEPA_X_MASTER_PROGRAM_SPEC.json)
- **Antigravity Dynamic Multi-Agent Workflow (`run_workflow`)**: [`jepa_x_master_expansion_workflow.py`](../../workflows/jepa_x_master_expansion_workflow.py) + [`jepa_x_master_expansion_workflow.json`](../../workflows/jepa_x_master_expansion_workflow.json)
- **CPU-Only Local-Repo & Oracle Readiness Harness**: [`jepa_x_benchmark_harness.py`](../../scripts/jepa_x_benchmark_harness.py)

Ordered step-by-step phases (strict 5-gate promotion ratchet between every phase):

0. **Phase 0 — `JEPA-LeanLM v3 → v4` Hardening (`I1`–`I8`)**: Clear `G3` (`RankMe ≥ 85.0` via `mid_top12`), apply `I1` stratified replay + KL anchor + goal-count shaping, `I3` LoRA-only EMA `Q=1024`, `I5` persistent `lean --server` + value head, `I6` error-trace repair, `I7` oracle-rejected hard negatives, and `I8` `7.62B Q4_K_M` cascade. Benchmarked on `HiveMind`, `SocrateAI-Scientific-Agora-LeanMaster`, `DualScaleSimulator`, `K3-DarkMatter`, `triangular-universal-optimality-lean`, plus `MiniF2F-Lean4`, `ProofNet-Lean4`, and `internlm/Lean-Workbook`.
1. **Priority #1 — `JEPA-SecLM` (Lowest Friction, Immediate Production Value):**
   - **Why first:** Direct extension of our sealed Run 7C benchmark (**`98.0%` CVE DPO accuracy / `0.9741` AUROC** with `-0.0042` / `-0.0309` prose drift and $\|B A V_0^\top\| = 8.44 \times 10^{-7}$).
   - **Local projects + public datasets:** `HiveMind` (`PRSecurityScanner`, `:8790` live shield) + **`xPersonaShield`**; Hugging Face `CyberNative/Code_Vulnerability_Security_DPO`, `DetectVul/devign`, `bstee615/bigvul`, `PrimeVul`, `CVEfixes`, `OSS-Fuzz`/`SecBench`.
   - **Oracle:** Sandboxed **Fuzzer (`libFuzzer`/`AFL++`) + `ASan`/`UBSan` + `Semgrep` + PoC regression tests + `PRSecurityScanner`**.
2. **Priority #2 — `JEPA-RustLM / Verus` (1-to-1 Transfer of Lean 4 Formal Mechanics to Systems Engineering):**
   - **Why second:** Exact 1-to-1 structural isomorphism with `JEPA-LeanLM` (`spec <-> verified body`, lifetime/generic $\alpha$-renaming, `rustc` + `Verus`/Z3 SMT).
   - **Local projects + public datasets:** **`rusty-SUNDIALS`** (`crates/cvode`, `ida`, `nvector`, `sundials-core`, `sundials-mcp`, `formal_proofs/RustySundialsProofs.lean`), **`rusty-Fenris-CMRR`** (public MIT); `verus-lang/verus`, `Asterinas`, `Kani`, `nuprl/MultiPL-E` (`humaneval-rs`/`mbpp-rs`), `bigcode/the-stack-v2-dedup` (Rust).
   - **Oracle:** **`rustc` borrow-checker + `Verus`/Z3 SMT + `cargo test`/`clippy`/`Miri`** + Lean 4 cross-spec verification.
3. **Priority #3 — `JEPA-BioLM` (Highest Pre-Existing Cross-Domain Empirical Signal):**
   - **Why third:** Across all 6 held-out scientific domains measured in our sealed receipts, **`bio_genomics` already exhibits the #2 highest NLL gain after Lean 4**: **`+0.3975` nat (`+0.398`)** in Run 8A and **`+0.5052` nat** in Run 7C!
   - **Local projects + public datasets:** **`SocrateAI-Scientific-Genetic`** (`28` Lean 4.34.1 theorems, `rust_solver/genetics.rs` via `rusty-SUNDIALS`, Inria GUDHI TDA, `36,000` dicodons); Hugging Face `OATML-Markslab/ProteinGym`, `katarinagresova/Genomic_Benchmarks_*` (9 datasets), `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`, `NCBI ClinVar`, `facebook/esmfold_v1`.
   - **Oracle:** **`ESMFold` (`pLDDT`, $\Delta\Delta G$) + Inria GUDHI `AlphaComplex` TDA + `rust_solver/genetics.rs` + ClinVar/ProteinGym experimental ground truth**.
4. **Priority #4 — `JEPA-PhysLM` (`rusty-SUNDIALS` Verified Stiff ODE / DAE / PDE Physics):**
   - **Why fourth:** Direct scientific-computing oracle via the user's formally specified **`rusty-SUNDIALS`** pure-Rust ODE/DAE solver suite (`cvode`, `ida`, `rusty-sundials-py`, `sundials-mcp`, `qf-*` quantum-fluid/astrophysics crates) + `SymPy` conservation checks.
   - **Local projects + public datasets:** **`rusty-SUNDIALS`**, **`SocrateAI-Scientific-DualScaleSimulator`**, **`SocrateAI-Scientific-CondensedMatterTheory`**, **`SocrateAI-Scientific-Agora-K3-DarkMatter`**; Hugging Face `PolymathicAI/the_well`, `PDEBench`, `AI-Feynman`, `SciCode1/SciCode`, `Hothan/OlympiadBench` (Physics), `camel-ai/physics`.
   - **Oracle:** **`rusty-SUNDIALS` (`CV_SUCCESS`, Jacobian stability, energy/mass/symplectic conservation $|\Delta E/E_0| < 10^{-6}$) + `SymPy` symbolic & dimensional checks**.
5. **Priority #5 — `JEPA-QuantumLM` (Quantum Circuits, Hamiltonians, QEC & Certified Quantum Advantage):**
   - **Why fifth:** Combines exact unitary/stabilizer verification with the user's **Cohn–Kumar planar universal optimality certified quantum-advantage benchmark** (`SocrateAI-Scientific-QuantumComputing`, `triangular-universal-optimality-lean`, and `rusty-SUNDIALS` `qf-gpe2d` / `qf-yukawa-crystal` classical glassy-trap controls!).
   - **Local projects + public datasets:** **`SocrateAI-Scientific-QuantumComputing`** (`docs/QC_STREAM1_BRAINSTORM.md`), **`triangular-universal-optimality-lean`**, **`rusty-SUNDIALS`** (`qf-gpe2d`, `qf-pgpe`, `qf-vlasov1d`, `qf-yukawa-crystal`), **`SocrateAI-Wolfram-Hypergraph`**; Hugging Face `Qiskit/qiskit_humaneval`, `MQT Bench`, `PennyLaneAI/pennylane-datasets`, `OpenFermion`, `Stim` QEC surface/color codes, `ArXiv quant-ph`.
   - **Oracle:** **`Qiskit`/`PennyLane`/`QuTiP`/`Stim` unitary equivalence ($\min_\phi \|U_{\text{pred}} - e^{i\phi} U_{\text{ref}}\|_F < 10^{-6}$), CPTP positivity, stabilizer syndrome check + `rusty-SUNDIALS` GPE/Yukawa classical control + Lean 4 Cohn–Kumar ground-state bound**.
6. **Phase 6 — Federated HiveMind Swarm Linear Fusion & Unified Zero-VRAM Router (`T23`)**: Compose all 6 $\ker(V_0)$ specialist adapters (`lean4_prover_p0`, `seclm_cve_p0`, `rust_verus_p0`, `biolm_genomics_p0`, `physlm_sundials_p0`, `quantum_p0`) via `:8096` zero-VRAM centroid routing or linear fusion ($\sum_i \alpha_i B_i A_i P_0$) + `1.54B Q8_0 → 7.62B Q4_K_M` JEPA-energy escalation (`I8`).

---

## 5. Non-Negotiable Pre-Registered Promotion Gates for Every JEPA-X Specialist

No JEPA-X specialist adapter is promoted to OpenRouter / HiveMind production unless **all 5 gates pass on sealed receipts**:

1. **Algebraic Null-Space Annihilation:** $\max_\ell \|B_\ell A_\ell V_{0,\ell}^\top\|_F < 10^{-5}$ (`ThinProjectedLoRALinear` in $\ker(V_0)$).
2. **Zero Catastrophic Prose Forgetting:** Dual-Prose (`WikiText-2` test + disjoint `LAMBADA`) NLL drift $\le +0.005$ nat.
3. **Symmetry-Invariant Representation Gain:** Positive verbatim and symmetry-transformed (e.g., $\alpha$-renamed / aliased / synonymous) `R@5` lift + `RankMe ≥ 85.0` (no dimensional collapse).
4. **Deterministic Oracle End-to-End Verification:** Verified `Pass@k` non-regression/gain over base AND `JEPA Best-of-k ≥ Random@1` against the domain's real execution/SMT/compiler oracle (not NLL proxies alone).
5. **Hardware, Cost & Security Hygiene:** Local T4 free VRAM floor `≥ 4,300 MiB`, CPU-only embedder (`0 MiB` VRAM), zero `/opt/hivemind/t4/` writes, zero GCP On-Demand TPUs, `PRSecurityScanner` `risk=0`, and zero private tokens.

---

## 6. Deep Experimental Improvements to Go Further (Grounded in Run 6F / 7 / 8 & Stage 2–3 Diagnostics)

Each improvement below directly resolves an empirically observed bottleneck or failure mode measured on our T4 runs and applies uniformly across **JEPA-LeanLM v4** and **JEPA-X (Tiers 1–3)**:

| # | Observed Experimental Bottleneck / Signal | Proposed Technical Improvement | Expected Impact & Transfer to JEPA-X |
| :--- | :--- | :--- | :--- |
| **I1** | **Online RL Mode Collapse & Sparse `{0,1}` Signal** (`Unproj_Kernel_GRPO_1.5b` drove `MiniF2F-Valid` `4.7% → 25.0%` by over-replaying 4 solved problems `Replay=74`, collapsing `MiniF2F-Test` `6.2% → 0.0%` & breaching prose drift `+0.00553/+0.00564`; `12/16` unsolved problems yielded `0` gradient) | **Stratified Replay + Adaptive KL/Entropy Floor + Dense Partial-Credit Oracle Shaping** inside $\ker(V_0)$: cap replay at `≤ 2` diverse proofs per theorem, anchor token-level KL to `Base` ($\beta_{\mathrm{KL}} \in [0.05, 0.10]$) + entropy bonus, and reward **intermediate oracle progress** (Lean goal-count reduction, Verus assertion pass count, ASan crash-free path coverage, SQL partial-table match) | Eliminates generalization collapse, increases effective RL gradient density by `5–10×`, and keeps $\|B A V_0^\top\| < 10^{-6}$ |
| **I2** | **Top-6 Depth Ceiling & `RankMe = 83.3` vs `85.0` Gate** (Run 8A/8C adapted only layers `22..27`; `Verb R@5 = 68.8%`, `Alpha R@5 = 57.8%`, `LeanTrap = 0.865`, yet `RankMe` stopped `1.7` pts short of `85.0` and deep algebraic abstractions live in frozen middle layers) | **Deep-Layer `mid_top12` $P_0$ (`layers 16..27`) + 3-Subspace Calibrated Basis $V_0^{\text{tri}}$** (`Prose + General Code + Base Formal Syntax`) with layer-adaptive SVD rank (`k=128` mid, `k=256` top) + unit-sphere VICReg (`0.35`) | Clears `G3` (`RankMe ≥ 85.0`) without moving goalposts; unlocks higher multi-step reasoning capacity on `AIME`/`IMO`/`ProofNet`/`Verus` |
| **I3** | **LoRA-Only EMA Momentum Target Encoder for `Q=512–1024` Negatives** (Run 8A Ablation 1 proved a naive stale FIFO queue collapsed `RankMe=42.5, LeanGain=-0.187`; `GradCache B=16` solved it cleanly but provides only `15` negatives/step) | **MoCo / I-JEPA LoRA-Only EMA Target** ($\Delta W_{\text{tgt}} \leftarrow 0.996\,\Delta W_{\text{tgt}} + 0.004\,\Delta W_{\text{online}}$): stores **only** the `< 40 MiB` LoRA `(A, B)` target weights (preserving $\Delta W_{\text{tgt}} \in \ker(V_0)$ by Theorem `T23`!) to feed a fresh `Q = 512–1024` centered unit-sphere negative queue | `32×–64×` more contrastive negatives at `< 40 MiB` VRAM overhead — eliminates stale-queue drift while pushing `Alpha R@5` and trap AUROC past `0.95+` |
| **I4** | **Generative Verbosity Interference Across Modalities** (Run 8A/8C CVE-DPO co-training dropped bare `:= by` continuation to `0/32` Core-32 & `0/48` MiniF2F-Test while setting retrieval/trap/CVE records) | **Decoupled Latent Energy Head + Zero-VRAM JEPA Task Router in $\ker(V_0)$**: keep one shared frozen backbone + one unified latent/energy embedder (`:8096`), and dynamically route or linearly compose ($\sum_i \alpha_i(x) B_i A_i P_0$, `T23`) clean domain-specialist generative adapters (`prover_p0`, `seclm_p0`, `rust_p0`, `biolm_p0`, `sql_p0`) | Zero cross-task generative interference; unlocks community-trained specialist plugins on HiveMind Swarm |
| **I5** | **Whole-Proof One-Shot Brittleness & Cold Import Latency** (Subprocess Mathlib import takes `~5.6s`/batch; our Pillar 3 `trace_state` JEPA-BFS prototype solved `int_diff_of_squares` in `12` calls while pruning `43` dead branches — `78%` search cut) | **Persistent Interactive REPL (`lean --server` / Pantograph) + Latent Distance-to-QED Value Head $V_\phi(z_{\text{state}})$** trained on real proof-step distances (`steps_remaining -> 0`) for **JEPA-Guided MCTS / Best-First Search** | `>100×` faster per-step kernel feedback (`~20 ms` vs `5.6s`), directly scaling `Pass@k` on multi-step `ProofNet`, `Verus`, `Foundry`, and `SQL` query planning |
| **I6** | **Near-Miss Rollouts Discarding Exact Compiler Diagnostics** (Majority of failed `7.62B` rollouts fail by 1–2 tactics, a missing lemma, or a type coercion, yet single-turn `Pass@8` ignores the compiler error trace) | **Multi-Turn Error-Trace-Conditioned JEPA Self-Repair** (`(Goal, Failed Attempt, Compiler/Fuzzer Trace) ↔ Minimal Patch`): combine `:8096` error-to-lemma retrieval with localized **Diff-Token DPO** (same mechanism that hit **`98.0%` / `0.9741` AUROC** on CVE diffs!) | Turns every oracle error message into structured repair guidance across Lean 4, `rustc`/Verus, ASan/CVE, `terraform plan`, and `Solidity`/Halmos |
| **I7** | **Online Adversarial Hard-Negative Mining from Real Failed Oracle Rollouts** (Static synthetic traps in Run 8A/8C plateaued at `0.858–0.865` AUROC vs `0.9422` for dedicated Run 6F) | **Self-Generated Oracle-Rejected Hard Negatives + Token-Localized Trap Margin (`T12`/`T16`)**: mine high-probability model rollouts that are *rejected* by the real oracle (`Lean 4`, `Verus`, `ASan`, `PostgreSQL`, `Halmos`) as hardest-possible contrastive negatives against verified passes, weighting the exact failing token span | Continuously hardens `Self-JEPA` reranker (`Self-JEPA@1 → Pass@8`) and eliminates subtle semantic hallucinations that fool standard log-prob scoring |
| **I8** | **`1.54B` vs `7.62B` Latency-Capability Frontier** (Core-32: `7.62B` tripled `1.54B` `9.4%` vs `3.1%`; Run 8C `7.62B` beat `1.54B` on `Alpha R@5` by `+17.2 pp` `57.8%` vs `40.6%`; `1.54B Q8_0` is `4×` faster at edge) | **Unified `7.62B Q4_K_M` GGUF Pipeline (`convert_hf_to_gguf.py` + `llama-quantize`) + JEPA-Energy Escalation Cascade**: serve `1.54B Q8_0` first and escalate to `7.62B Q4_K_M` on volunteer RTX 2070 / Swarm nodes only when JEPA latent energy exceeds $\tau$ or the oracle rejects | Achieves `7.62B` `Pass@k` at `~25–40%` of `7.62B` GPU compute cost, fitting cleanly inside HiveMind's `$150/mo` GCP + volunteer-GPU budget |

### Suggested Immediate Execution Order (High ROI per T4 Hour)
1. **Immediate (Right after Stage 2 `task-1154`)**: **I2 (`Run8E_15B_MidTop12_DualP0`, layers `16..27`, `vicreg=0.35`, ~10 min T4)** to close `G3` (`RankMe ≥ 85.0`) + **I8 (`7.62B Q4_K_M` GGUF export via `convert_hf_to_gguf.py`, CPU-only `0 MiB` VRAM)**.
2. **Next Sprint (v4 Prover)**: **I1 (Stratified Replay + Goal-Count Shaping + KL Anchor)** + **I5 (Persistent `lean --server` / Pantograph + Value Head)** + **I6 (2-Turn Error-Trace Self-Repair)** + **I7 (Oracle-Rejected Hard-Negative Mining)**.
3. **JEPA-X Phase 1 (Post-Release `v3.5.6`)**: **I3 (LoRA-Only EMA `Q=1024`)** + **I4 (Zero-VRAM JEPA Task Router in $\ker(V_0)$)** deployed first on **`JEPA-SecLM`** (Fuzzer/ASan), **`JEPA-RustLM / Verus`**, and **`JEPA-BioLM`** (ProteinGym/ClinVar/ESMFold).

---

## 7. Season 36 (`Wave 31` — Active Swarm Operations & User-Case Plan, `2026-12-06`)

User & operator guide: **[`docs/JEPA_X_USER_GUIDE.md`](../JEPA_X_USER_GUIDE.md)** · Bilingual `10–1,000` GPU scale & `Reachy Mini` / Polytechnique / `Mistral Crash Dynamics` alliance plan: **[`JEPAXatacaleplan.md`](../../JEPAXatacaleplan.md)** · Zenodo `v2.0.0`: **[`10.5281/zenodo.24868986`](https://doi.org/10.5281/zenodo.24868986)** · Reachy Mini guide: **[`docs/REACHY_MINI_JEPA_INTEGRATION.md`](../REACHY_MINI_JEPA_INTEGRATION.md)**.

> **Charter & Cost Reminder:** Every task below obeys the **`0.00 EUR / 0.00 USD` Non-Monetary Compute-Reciprocity Charter** (`PTS` / `$HIVE` confer strictly reciprocal computing processing only) and the **`<= $150/mo` GCP Budget**.

| Task ID | Use Case / Lever | Target Subsystem | Deliverable & Acceptance Gate | Reciprocal Points (No Money) |
| :--- | :--- | :--- | :--- | :---: |
| **`HM-S36-01`** | **2-Turn Verifier-in-the-Loop SDK & Agent Anti-Hallucination Gate** | `src/hivemind/jepa/jepa_x_specialist_router.py`, `jepa_leanlm_server.py`, `docs/JEPA_X_USER_GUIDE.md` | Wire & document `/v2/jepa-x/repair-prompt` (`build_jepa_x_turn2_repair_messages`) across autonomous R&D, code, and theorem-proving agents. | `2,500 PTS / $HIVE` |
| **`HM-S36-02`** | **Community 40 MB `OpenTrainer` `p0_oracle_lora` Flywheel** | `src/hivemind/boinc/`, `scripts/verify_jepa_x_6way_federated_fusion.py` | Package `p0_oracle_lora` workunits (`8–12 GB` GPUs, `||BAV0^T|| < 1e-5`, `PRSecurityScanner risk=0`), CPU $T_{23}$ + Top-$k$ merging. | `3,500 PTS / $HIVE` |
| **`HM-S36-03`** | **Self-Hosted On-Prem DevSecOps PR Gate (`JEPA-SecLM`)** | `hivemind-jepa-seclm:v2`, `src/hivemind/security/pr_security_scanner.py`, `scripts/seclm_cve_oracle_verifier.py` | Local confidential CI/PR gate pairing `ASan`/`UBSan` + `PRSecurityScanner`. | `3,000 PTS / $HIVE` |
| **`HM-S36-04`** | **Critical Systems & Open Robotics Pack (`RustLM + PhysLM + Reachy Mini`)** | `hivemind-jepa-rustlm:v2`, `hivemind-jepa-physlm:v2`, `src/hivemind/jepa/reachy_mini_jepa.py` | Formally verified Verus/SUNDIALS/`DOP853` digital twin + `JEPA-ReachyMini-v1` + `JEPA-ControlLM`. | `3,000 PTS / $HIVE` |
| **`HM-S36-05`** | **Wave 3 Polite-GPU Target Closure & `Challenge-X1..X4`** | `scripts/jepa_x_v2_autonomous_improvement_loop.py`, `JEPAXatacaleplan.md` | Non-intrusive Wave 3 target closure (`RustLM`, `SecLM Patcher`, `QuantumLM`, `Kepler`) + `l'X`/`LeRobot`/`Mistral Crash Dynamics` research tracks. | `3,500 PTS / $HIVE` |

---

## 8. Post-Audit Loop Hardening, New HiveMind Models & 2026–2027 Campaign Launch (`2026-12-14`)

- **Loop Hardening (`M4.1`/`M4.2` & Validation-Only Selection):**
  - [`small_case_gpu_validator.py`](../../src/hivemind/jepa/small_case_gpu_validator.py) now executes real Turing-safe AMP autocast (`amp_dtype="float16"` on SM 7.5, `"float32"` on CPU) and balanced `ker(V_0)` conditioning, clearing `RankMe > 20` on CPU dry-run (`49.36 / 48.47`, `||BAV0^T|| = 3.73e-7`, `M4.1 = ACHIEVED`) ready for the T4 + RTX 2070 `M4.2` re-run.
  - [`jepa_x_v2_autonomous_improvement_loop.py`](../../scripts/jepa_x_v2_autonomous_improvement_loop.py) now enforces strictly disjoint `(train, validation, test)` splitting via `split_train_validation_tasks`, selecting checkpoints on `validation` only and scoring `test` once at the end.
- **New Models Integrated Across HiveMind (`8 → 11` `ker(V_0)` Specialists):**
  - Added `hivemind/jepa-controllm-v2`, `hivemind/jepa-reachy-mini-v1`, and `hivemind/jepa-crashlm-v1` (plus honest Dec 13–14 `audit_note` annotations across all 11 specialists) into [`jepa_x_specialist_router.py`](../../src/hivemind/jepa/jepa_x_specialist_router.py), [`catalog.py`](../../src/hivemind/router/catalog.py), [`jepa_leanlm_server.py`](../../src/hivemind/jepa/jepa_leanlm_server.py), [`hivemind_producer_agent.py`](../../src/hivemind/router/hivemind_producer_agent.py), and the public OpenRouter gateway (`/v1/hivemind/jepa-x/models`, `/v1/hivemind/jepa-x/route`, `/v1/hivemind/jepa-x/repair-prompt`).
- **Coordinated Campaign Hub (`/xmas-jepa`, `/challenge-x`, `/v1/hivemind/campaigns/jepa-x-2026`, `/calendar/jepa-x-xmas-2026.ics`) & Launch Kits:**
  - **Christmas 2026 Massive Campaign (`Dec 15 – Jan 5`):** [`docs/campaigns/XMAS_2026_MASSIVE_CAMPAIGN_KIT.md`](../campaigns/XMAS_2026_MASSIVE_CAMPAIGN_KIT.md)
  - **Yann LeCun & Randall Balestriero Open-Science Support Campaign:** [`docs/campaigns/YANN_LECUN_SUPPORT_CAMPAIGN_KIT.md`](../campaigns/YANN_LECUN_SUPPORT_CAMPAIGN_KIT.md)
  - **École Polytechnique (`l'X`) Students & Reachy Mini / `LeRobot` Robotics Kit:** [`docs/campaigns/POLYTECHNIQUE_X_STUDENTS_AND_ROBOTICS_KIT.md`](../campaigns/POLYTECHNIQUE_X_STUDENTS_AND_ROBOTICS_KIT.md)

---

## 9. JEPA-X² (`JEPA-X^2`) Continuous GPU-Train / CPU-Infer Roadmap (`2026-12-16`)

Following the merge of PRs `#1160`, `#1161`, `#1163`–`#1168` (`main @ 22051cb`) and the delivery of **JEPA-X²** (`PR #1169`, `3/3 CI pass` — torch-free `int8` E8 11-specialist certified router, $\ker(V_0)$ `TSV-M` whitening, `/v2/jepa-x2/*` FastAPI, and outward-rounded DiLoCo Multi-Krum/EF21/Nesterov interval certification), the next multi-sprint continuous loop is codified in:

- **Detailed Continuous Roadmap & Step-by-Step Workflow:** [`docs/roadmap/JEPA_X2_CONTINUOUS_LOOP_ROADMAP_2026_2027.md`](./JEPA_X2_CONTINUOUS_LOOP_ROADMAP_2026_2027.md)
- **Executable 6-Stage Pipeline & FinOps Ratchet:** [`src/hivemind/jepa/jepa_x2_continuous_pipeline.py`](../../src/hivemind/jepa/jepa_x2_continuous_pipeline.py) + [`scripts/run_jepa_x2_continuous_campaign.py`](../../scripts/run_jepa_x2_continuous_campaign.py)
- **Stage 2 Deterministic CPU Python Oracle (12 Tasks):** [`scripts/python_jepa_x2_oracle_verifier.py`](../../scripts/python_jepa_x2_oracle_verifier.py)
- **Machine-Readable Workflow Manifest:** [`workflows/jepa_x2_gpu_train_cpu_infer_workflow.json`](../../workflows/jepa_x2_gpu_train_cpu_infer_workflow.json)

**Canonical Execution Order (warm-starting strictly from prior campaign checkpoints):**
1. **Lean 4** (`jepa_leanlm_run8d_7b_p0_kernel_grpo.pt` / `run8f`) →
2. **Python** (`jepa_security_v2_7b_p0.pt` / `jepa_seclm_15b_p0.pt`) →
3. **Rust** (`jepa_rust_verus_v2_7b_p0.pt`) →
4. **Bio** (`jepa_bio_v2_7b_p0.pt`, B2 `>= 12` val guard) →
5. **Physics** (`jepa_phys_v2_7b_p0.pt`, 5-seed + Kepler) →
6. **Quantum** (`jepa_quantum_v2_7b_p0.pt`, real pytest + dedup `N > 250`).

All training runs execute strictly on ephemeral self-destructing Spot GPUs (`~1.96 USD` full 6-stage cycle on T4 Spot / `~3.92 USD` on L4 Spot, well inside the `150 USD/mo` budget) or free local RTX 2070, while all inference and oracle verification run strictly on **CPU (`0 MiB` GPU VRAM)**.

---

## 10. Loop 1 / `v0.9.0` / `WSP-0` Integration, 2025–2026 Literature Synthesis & CPU-Validated JEPA-X² Implementation Plan (`2026-12-26`)

Full independent V2 review & implementation dossier: **[`docs/JUNIOR_LOOP1_WSP0_V2_REVIEW_AND_JEPAX2_PLAN_2026-12-26.md`](../JUNIOR_LOOP1_WSP0_V2_REVIEW_AND_JEPAX2_PLAN_2026-12-26.md)** · Deterministic CPU concept validation code & receipt (`0 MiB` GPU): **[`src/hivemind/jepa/jepax2_cpu_concept_validator.py`](../../src/hivemind/jepa/jepax2_cpu_concept_validator.py)** + **[`artifacts/experiments/E_JEPAX2_CPU_CONCEPT_VALIDATION_2026-12-26.json`](../../artifacts/experiments/E_JEPAX2_CPU_CONCEPT_VALIDATION_2026-12-26.json)** (`receipt_sha256`: `3f93877282258f43a1d0a3ec068a2d827f04c793a14d3f1dc7bfc527d69d32ab`).

### 10.1 Audited Release `v0.9.0`, Junior Loop 1 & `WSP-0` Findings
- **Junior Loop 1 (`100` counted tasks, `528` draws, `qwen3.5:9b`, `AgoraSwarmHermes @ b39870e`):** **`44/100` (`44%`) direct successes**, **`61/100` (`61%`) cumulative** after correction, `39/100` frontier patches, and **`19/99` (`19.2%`) false descriptions** (below the `20%` kill bar, mirroring the cross-repo pilot `4c11ed8d...e8028a` where `LM-T01` passed Lean with a vacuous negative control).
- **`WSP-0` Failure Census (`282/528` failed draws):** Only **`11/528` (`2.1%`)** are weight-editable blockers (`5` loops, `3` 2048-token run-ons, `3` format omissions -> `< 1 pt` WSP headroom), matching six 2026 WSP follow-up papers (`arXiv:2612.19633`, `2612.07194`, `2611.39858`, `2612.25872`, `2612.32829`, `2612.27474`). Meanwhile, `76` (`27.0%`) are conventions (at most **`38`** draws addressed as an upper bound by `v0.9.0` `ruff`/`cargo fmt`), `38` (`13.5%`) are policy/fidelity (`strict_blocks`/`self_repair` in `v0.9.0`), and **`157` (`55.7%`, incl. `88` hidden acceptance)** are **Skill** — the true target for **JEPA-X²** judging and post-Loop-1+2 generator LoRA distillation.
- **Loop 2 Scope (`2026-12-26` owner decision):** `50` counted tasks (`25` maintenance, `16` tests, `9` improvements) + `20` Loop-1 anchors, primary target **`>= 20%` autonomous open-weight mode** (attempt 1 + mechanical repair, zero frontier feedback), zero escalation patches, one flaky-CI re-run before Kill 4.

### 10.2 Audited 2025–2026 Literature & CPU Sanity/Concept Checks (`0 MiB` GPU, `11.167 s`)

| Pillar / Paper | CPU Measurement (`E_JEPAX2_CPU_CONCEPT_VALIDATION_2026-12-26.json`) | Actionable Impact on JEPA-X² -> X³/X⁴ |
| :--- | :--- | :--- |
| **V1: `SADL` (`arXiv:2611.21596`, this PR's `q`/`k` form) vs `SIGReg`** | Pre-norm vs post-norm raises supply `k` `7.7x–8.4x`; adding `SADL` adds `1.37x` (`1e-3`) / `1.11x` (`4e-3`) while further lowering `RankMe(H)` at `B=32` (`14.52 -> 13.25`). | **MIXED:** Do not enable `SADL` blindly; `B >= 64`/GradCache on T4 (`E-SADL-01`, gated on `dead_dims <= 15%` M4.2 formula / `normalized RankMe >= 0.80` vs same-session untrained base) remains an untested hypothesis. |
| **V2: `JEPA-DNA` (`arXiv:2602.17162v4`) 2-Stage Freeze + `ker(V_0)` `P_0` + Det. `VICReg` + Latent `[MASK]`** | `0.0` early drift (by construction via `requires_grad=False`), `max \|\|Delta W V_0^T\|\|_F = 1.169e-10` (structural `P0` round-off), `RankMe(H) = 24.667` (untrained frozen base), identical final EMA cosine (`0.8628`) across arms. | **SANITY CHECK BY CONSTRUCTION:** Wiring verified mechanically; real downstream 7B `VICReg`/freeze benefit to unblock `E17-v2` must still be tested on T4. |
| **V3: `JEPA-DNA` Table 13 (`SGDM 0.9` vs `AdamW`, different LR/WD)** | `SGDM`: `0.7068 ± 0.0176` (`RankMe 23.40`) vs `AdamW`: `0.7020 ± 0.0135` (`RankMe 24.35`). | **INCONCLUSIVE ON CPU:** Keep `SGDM (0.9)` strictly as a 3-seed T4 ablation arm for Rust-B seed-variance stabilization. |
| **V4: `INTACT` (`arXiv:2607.26056`) + `Guarded-A-CBF` on `ReachyMiniState` (1 seed `3072`)** | Unshielded Direct: `0/12` safe (`min CBF = -0.9957`, `54.08°`, `0.371 ms`). `Guarded-A-CBF`: `12/12` safe by construction (`min CBF = +0.0070`, `51.91°`, `1.326 ms/step`). | **SHIELD SAFETY BY CONSTRUCTION:** Unshielded `INTACT` is less safe than the scripted training policy (`12/12` safe); multi-seed + MPC + `DOP853` evaluation required (`INTACT-Zero` excluded as `UNVERIFIED_DEMO`). |

### 10.3 Revised Execution Sequence (JEPA-X² First, Then Dec 29+ X³/X⁴ Prototyping)
1. **ASH T4 Watcher Pre-Flight (`LL-42-e`) + Loop 2 (`v0.9.0`):** Fix CUDA `torch` in ASH T4 watcher (`peak_vram_mib > 0` fail-closed check) and run Loop 2 (`50` tasks + `20` anchors, `>= 20%` autonomous target).
2. **JEPA-X² Judge Calibration on Loop 1's `528` Stored Draws:** Replay & cluster-calibrate the `JEPA-X² DPO v4` judge (anchors excluded) against hidden-acceptance (`88`) and false-description (`19/99`) failures; activate reranking only at calibrated `AUROC >= 0.65`.
3. **Unblock `GWAYA v2` (`E17-v2`) & Specialist Floors -> Post-Loop-1+2 Generator LoRA:** Apply `V2` (2-stage freeze + det. `VICReg` + oracle good views in `ker(V_0)`), ablate `V3` (`SGDM`) on Rust-B, close Quantum/Security floors, then distill a `ker(V_0)` generator LoRA (strictly excluding every Loop-1/Loop-2 anchor draw from the distillation corpus; `>= +5 pts` gate measured against the **Loop-2 anchor result**, not Loop 1's).
4. **JEPA-X³ / X⁴ Prototyping (Dec 29+):** Run preregistered `E-SADL-01` (`B >= 64`), `E-INTACT-01` (`DOP853` twin horizon `H=15–20`), Procrustes $Q \in O(k)$ alignment, `E7b-1` `3x` terminal KV sharing, and `E8`/`Leech` compression (`PR #1272`).
