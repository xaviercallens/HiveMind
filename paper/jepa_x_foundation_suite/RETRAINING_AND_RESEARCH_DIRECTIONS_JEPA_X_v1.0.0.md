# JEPA-X v1.0.0: Complete Reproducible Retraining Procedure, Failure-Driven Improvement Proposals & Open Research Directions

**Author:** Xavier Callens (Project HiveMind / SocrateAI Scientific Agora / AutoevolveAI)  
**Date:** December 3, 2026  
**License:** AGPL-3.0 (Code & Scripts) / CC-BY-4.0 (Papers, Receipts & Documentation)  
**GitHub Repository:** https://github.com/xaviercallens/HiveMind  
**Hugging Face Hub Collection (14 Public Repositories):** https://huggingface.co/callensxavier  
**Companion LeCun Tribute Monograph (v6.0.0):** DOI `10.5281/zenodo.24767491` (Concept DOI `10.5281/zenodo.24683070`)

---

## 1. Hardware, Environment & Safety Governance

All 7 JEPA-X specialist families (`1.54B fp16 mid_top12` and `7.62B NF4 top6`, 14 total `ker(V_0)` adapters) were trained and verified on a **single commodity NVIDIA Tesla T4 (`15,360 MiB` VRAM)** under strict operational guardrails:

1. **VRAM Floor Guard (`>= 4,300 MiB` free VRAM)**: Every trainer invokes `check_vram_guard()` before loading, during Stage A, and after every Stage B GRPO round. Always set:
   ```bash
   export PYTHONUNBUFFERED=1
   export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
   export HF_HOME=/path/to/hf_cache
   ```
2. **Zero-VRAM Scientific Oracle Isolation**: Deterministic scientific & formal verifiers (`BioPython 1.88`, `Inria GUDHI 3.13.0`, `SymPy 1.14.0`, `SciPy 1.17.1`, `Qiskit 2.6.2`, `Stim 1.16.0`, `QuTiP 5.3.1`, `Verus 0.2026.11.29 + Z3 4.16.0`, `gcc -fsanitize=address,undefined`, `Lean 4 / Mathlib4 v4.34.1`) execute strictly on CPU (`0 MiB` GPU VRAM) in an isolated scientific virtualenv (`jepa_x_sci_venv`).
3. **Mathematical Zero-Forgetting Contract ($P_0 = I - V_0^\top V_0$)**: Every LoRA update is projected onto the orthogonal complement of the top-95%-variance Dual-Prose activation subspace $V_0$ (calibrated jointly on 128 disjoint `WikiText-2` + 128 disjoint `LAMBADA` passages) after every optimizer step via `ThinProjectedLoRALinear.project_in_place()`, guaranteeing $\|B A V_0^\top\|_F < 10^{-5}$ (formally machine-checked in `lean4/JepaLeanMMLeCunSpec.lean`, Theorems `T1`–`T24`, `0 sorry`).

---

## 2. Step-by-Step Reproducible Retraining Procedure (Phase 0 -> Phase 6)

### 2.1 Environment Setup
```bash
git clone https://github.com/xaviercallens/HiveMind.git
cd HiveMind

# 1. Core PyTorch + Transformers + BitsAndBytes training environment (Python 3.11 + CUDA)
uv sync

# 2. Isolated CPU Scientific Oracle venv (BioPython, GUDHI, SymPy, SciPy, Qiskit, Stim, QuTiP)
uv venv /opt/jepa_x_sci_venv --python 3.11
uv pip install --python /opt/jepa_x_sci_venv/bin/python \
  biopython==1.88 gudhi==3.13.0 sympy==1.14.0 scipy==1.17.1 \
  qiskit==2.6.2 stim==1.16.0 qutip==5.3.1 pytest

# 3. Formal Rust/Verus + Z3 oracle (Ubuntu GLIBC >= 2.27 compatible)
# Install Verus 0.2026.11.29, Z3 4.16.0, and rustup toolchain 1.100.0
rustup toolchain install 1.100.0-x86_64-unknown-linux-gnu --profile minimal

# 4. Formal Lean 4 + Mathlib4 v4.34.1 verification (27/27 theorems, 0 sorry)
lake env lean lean4/JepaLeanMMLeCunSpec.lean
```

### 2.2 Phase 0 — `JEPA-LeanLM v3` (Lean 4 Formal Proving, Epistemic Trap Scoring & CVE DPO)
```bash
# Run 8E mid_top12 (1.54B layers 16..27) + Run 8F Hyperspherical Uniformity (RankMe=106.2, LeanTrap AUROC=0.9187)
python3 -u scripts/run_jepa_leanlm_run8_overnight_limits_t4.py --scales 1.5b 7b

# Official Mathlib4 v4.34.1 MiniF2F-Test (48) & ProofNet-Lean4 (32) Online P_0-Kernel-GRPO (3.00x Base at 7.62B NF4)
python3 -u scripts/run_jepa_leanlm_minif2f_proofnet_kernel_rl_p0_t4.py --scales 1.5b 7b
```
- **Published HF Repos**: `callensxavier/jepa-leanlm-v3` & `datasets/callensxavier/jepa-leanlm-v3-benchmark`.

### 2.3 Step 1 — `JEPA-SecLM` (CyberNative CVE DPO Reviewer + Concise C/Python ASan/UBSan Patcher)
```bash
# Verify 16/16 C-ASan/UBSan + Python CWE PoC oracle self-test first
python3 scripts/seclm_cve_oracle_verifier.py --self-test

# Train 1.54B & 7.62B NF4 Dual-Prose P_0 + ASan-GRPO (Lesson I4: keep Reviewer & Patcher as separate ker(V_0) adapters!)
python3 -u scripts/run_jepa_seclm_p0_t4.py --scales 1.5b 7b --steps-15b 180 --steps-7b 140 --rl-rounds 3 --num-samples 8
```
- **Published HF Repos**: `callensxavier/jepa-seclm-v1` & `datasets/callensxavier/jepa-seclm-benchmark-v1`.

### 2.4 Step 2 — `JEPA-RustLM / Verus` (Verus 0.2026 + Z3 4.16 SMT + MultiPL-E `humaneval-rs`)
```bash
# Verify 16/16 real Verus + Z3 SMT proofs + local rusty-SUNDIALS (113 tests) & rusty-Fenris-CMRR (6 tests)
python3 scripts/rust_verus_oracle_verifier.py --self-test

# Train 1.54B & 7.62B NF4 Dual-Prose P_0 + Verus-SMT-GRPO (achieves 100% 8/8 Verus SMT & 95.8% humaneval-rs at 7.62B)
python3 -u scripts/run_jepa_rustlm_p0_t4.py --scales 1.5b 7b --steps-15b 160 --steps-7b 120 --rl-rounds 3 --num-samples 8
```
- **Published HF Repos**: `callensxavier/jepa-rustlm-verus-v1` & `datasets/callensxavier/jepa-rustlm-verus-benchmark-v1`.

### 2.5 Step 3 — `JEPA-BioLM` (Synonymous-Codon Invariant Genomics + BioPython 1.88 + Inria GUDHI 3.13 TDA)
```bash
/opt/jepa_x_sci_venv/bin/python scripts/biolm_oracle_verifier.py --self-test
python3 -u scripts/run_jepa_x_sci_specialist_p0_t4.py \
  --domain bio --scales 1.5b 7b --steps-15b 140 --steps-7b 110 --rl-rounds 3 --num-samples 8
```
- **Published HF Repos**: `callensxavier/jepa-biolm-v1` & `datasets/callensxavier/jepa-biolm-benchmark-v1`.

### 2.6 Step 4 — `JEPA-PhysLM` (`rusty-SUNDIALS` Stiff ODE Conservation + SymPy/SciPy + SciCode)
```bash
/opt/jepa_x_sci_venv/bin/python scripts/physlm_sundials_oracle_verifier.py --self-test
python3 -u scripts/run_jepa_x_sci_specialist_p0_t4.py \
  --domain phys --scales 1.5b 7b --steps-15b 140 --steps-7b 110 --rl-rounds 3 --num-samples 8
```
- **Published HF Repos**: `callensxavier/jepa-physlm-sundials-v1` & `datasets/callensxavier/jepa-physlm-sundials-benchmark-v1`.

### 2.7 Step 5 — `JEPA-QuantumLM` (Qiskit 2.6 + Stim 1.16 + QuTiP 5.3 + Cohn–Kumar Optimality)
```bash
/opt/jepa_x_sci_venv/bin/python scripts/quantumlm_oracle_verifier.py --self-test

# 1.54B full training (zero-false-negative InfoNCE without replacement + QiskitHumanEval-Hard multi-view)
python3 -u scripts/run_jepa_x_sci_specialist_p0_t4.py \
  --domain quantum --scales 1.5b --steps-15b 140 --rl-rounds 3 --num-samples 8

# 7.62B NF4 small-N regularized training (prevents 7B SFT memorization; lifts Self-JEPA@1 to 25.0% = 4.0x Rand@1!)
python3 -u scripts/run_jepa_x_sci_specialist_p0_t4.py \
  --domain quantum --scales 7b --steps-7b 70 --lr-7b 6e-5 --sft-weight 0.08 \
  --rl-rounds 2 --grpo-lr 1.2e-5 --num-samples 8 --merge-existing
```
- **Published HF Repos**: `callensxavier/jepa-quantumlm-v1` & `datasets/callensxavier/jepa-quantumlm-benchmark-v1`.

### 2.8 Phase 6 — 6-Way Federated HiveMind Swarm Linear Fusion in $\ker(V_0)$ (Theorem `T23`)
```bash
# Exact thin-QR (192x192) float64 CPU SVD fusion (0 MiB VRAM) + T4 empirical Dual-Prose V_0 & NLL verification
python3 -u scripts/verify_jepa_x_6way_federated_fusion.py --scales 1.5b 7b --rank 64 --verify-on-t4
```
- **Published HF Repos**: `callensxavier/jepa-x-swarm-fused-v1` & `datasets/callensxavier/jepa-x-swarm-benchmark-v1`.

### 2.9 Reproducing Hugging Face & Zenodo Open-Science Releases
```bash
# Hugging Face (14 repositories under callensxavier/)
python3 scripts/publish_jepa_x_model_bundle_hf.py --check-auth
python3 scripts/publish_jepa_x_model_bundle_hf.py --push-all-staged

# Zenodo (with pre-reserved DOI injection, zero-private-token hygiene gate & 100% remote MD5 verification)
python3 scripts/publish_jepa_x_suite_zenodo.py --version 1.0.0
```

---

## 3. Concrete Failure-Driven Proposals to Train & Improve Further (v1.1 -> v2.0)

Every improvement proposal below is grounded directly in an observed negative (`❌`) test case from our sealed experimental receipts:

1. **JEPA-PhysLM v1.1 — Symplectic & High-Precision Conservation Curriculum** *(already implemented in PR #1140)*:
   - *Observed failure*: `phys_test_kepler_conservation`, `phys_test_lotka_volterra_invariant`, and `phys_test_pendulum_energy` scored `0/8` because models emitted default explicit `RK45` integrators whose energy drifted $|\Delta E/E_0| > 10^{-6}$.
   - *Actionable fix*: Retrain `physlm_sundials_p0` on the upgraded 19-task curriculum (`phys_train_verlet_harmonic_energy`, `phys_train_dop853_anharmonic_conserved`, `phys_train_verlet_central_angular_momentum`) + add dense energy-drift shaping reward $r_{\text{energy}} = \exp(-10^5 |\Delta E / E_0|)$ during `P_0-Oracle-GRPO`.
2. **JEPA-BioLM v1.1 — Multi-Frame Reading-Frame & Biophysics API Calibration** *(curriculum shipped in PR #1140)*:
   - *Observed failure*: `bio_test_longest_orf` (`0/8`) missed 3-frame reading-frame scanning; `bio_test_isoelectric_point` drifted on `7B` (`7/8 -> 1/8`).
   - *Actionable fix*: Retrain `biolm_genomics_p0` with `sft_weight=0.15` (gentle regularization discovered in Step 5) on the 18-task curriculum (`bio_train_three_frame_start_count`, `bio_train_net_charge_ph7`), and extend View B to real **ProteinGym DMS fitness scores & ClinVar pathogenicity labels**.
3. **JEPA-QuantumLM v1.1 — Stim QEC & QuTiP Open-System Expansion** *(curriculum shipped in PR #1140)*:
   - *Observed failure*: `q_test_stim_rep3_syndrome` & `q_test_qutip_cptp_depolarizing` (`0/8`), plus small-$N$ `7B` SFT overfitting (`l_sft = 0.007`).
   - *Actionable fix*: Retrain with `--sft-weight 0.08 --lr-7b 6e-5 --grpo-lr 1.2e-5` on the 18-task curriculum (`q_train_stim_x_error_detector` using `X_ERROR(1.0)` + `DETECTOR`, `q_train_qutip_dephasing_kraus`), and add 200 synthetic circuit-equivalence pairs verified by `Qiskit Operator.equiv` to expand the disjoint training pool from `N=31` to `N>200`.
4. **JEPA-SecLM v1.1 — Production Deployment of Lesson `I4` Modular `ker(V_0)` Routing** *(router shipped in PR #1140)*:
   - *Observed finding*: Co-supervising verbose natural-language CyberNative DPO (`95.0% / 0.9375 AUROC`) inside the same generative LoRA degraded concise C/Python ASan patching (`50.0% -> 12.5%`).
   - *Actionable fix*: Keep `seclm_reviewer_p0` and `seclm_asan_patcher_p0` strictly decoupled inside `src/hivemind/jepa/jepa_x_specialist_router.py`, and scale `seclm_asan_patcher_p0` with AFL++/LibFuzzer crash-reproducer oracles targeting CWE-787/416/611.
5. **JEPA-LeanLM v4 — MCTS + Zero-VRAM `:8096` Mathlib4 Premise Retrieval**:
   - *Observed failure*: Competition Olympiad problems (`aime_1983_p2`, `aime_1988_p8`, `aime_1990_p15`) remain `0/8` under single-shot generation.
   - *Actionable fix*: Pair `P0_Kernel_GRPO_7b` (`3.00x` Base) with our verified Pillar 3 `trace_state` JEPA-BFS (`78%` branch pruning) and `:8096` Run 6F/8F zero-VRAM premise retriever (`RankMe=106.2`, `AUROC=0.9187`) for 32-step interactive Lean 4 proof search.

---

## 4. Open Research Directions (JEPA-X Tier 3 & Beyond)

1. **Tier 3 — Verifiable Software Infrastructure & Formal Law**:
   - **`JEPA-SQL / InfraLM`**: View A = Schema + natural-language intent / security policy $\leftrightarrow$ View B = SQL query / Terraform plan / OPA Rego rule; Symmetry = table/column aliasing & relational algebra rewrites; Oracles = PostgreSQL/SQLite `EXPLAIN` + result equivalence, `opa eval`, `terraform plan` + Checkov/Trivy (Datasets: BIRD-SQL, Spider 2.0, Checkov IaC).
   - **`JEPA-ContractLM`**: View A = Accounting/legal invariant specification $\leftrightarrow$ View B = Solidity/Move/Catala code; Symmetry = identifier renaming & modifier factoring; Oracles = Foundry / Halmos / Certora SMT & Catala compiler (Datasets: Code4rena / Sherlock / Immunefi vulnerable$\leftrightarrow$patched audits, Catala statutory corpus).
2. **Dynamic Subspace Capacity & Multi-Rank `ker(V_0)` Budgeting**:
   - Our Phase 6 measurement reveals that 6 independent scientific specialists have pairwise Frobenius cosine `mean |cos_ij| ~ 0.035` inside `ker(V_0)` — leaving enormous untapped orthogonal capacity (`nullspace_dim = 595..2732` per projection!). Investigating how many domains $N_{\max}$ can be fused before interference exceeds `0.10`, and designing **adaptive rank-allocation** (`r=64` edge / `r=128` 99.95%-energy deep fusion), is a rich theoretical & empirical frontier.
3. **Cross-Scale Null-Space Distillation (`7.62B -> 1.54B`)**:
   - Transferring verified oracle trajectories from `7.62B NF4` (`100%` Verus SMT, `87.5%` BioPython/GUDHI, `3.00x` MiniF2F) into `1.54B mid_top12` adapters strictly inside `ker(V_0)` enables edge-deployable CPU/GGUF formal assistants (`< 1.6 GB RAM`) with near-7B verification accuracy.
4. **Decentralized 100-Producer Volunteer GPU Swarm (`Theorem T23` Federated Learning)**:
   - Because `ker(V_0)` is closed under arbitrary weighted linear combinations and thin-QR `192 x 192` SVD runs in ~2 seconds on CPU (`0 MiB` GPU VRAM), volunteer contributors on heterogeneous consumer GPUs (`RTX 2070/3060/4090`, Spot T4s) can asynchronously train domain-specific `P_0` adapters against local deterministic oracles and submit cryptographic SHA-256 receipts to the HiveMind coordinator for zero-forgetting algebraic aggregation.
5. **Exact Symplectic & Conservation-Law Neural Oracles**:
   - Extending deterministic conservation checks (`rusty-SUNDIALS` Robertson `2.89e-15`, Noether invariants, CPTP trace preservation, Verus SMT postconditions) into continuous dense rewards for `P_0-Oracle-GRPO` bridges formal verification and scientific machine learning without reward hacking.
6. **Epistemic Calibration & Trap Detection Across Scientific Domains**:
   - Generalizing `JEPA-LeanLM`'s Tri-Axial Epistemic Trap Gate (`LeanTrap AUROC = 0.9187`) to detect plausible-but-invalid physical approximations (non-conserving ODE steps), subtle genomic frame shifts, non-unitary quantum gates, and sneaky C/Rust UB before expensive solver/compiler execution.
