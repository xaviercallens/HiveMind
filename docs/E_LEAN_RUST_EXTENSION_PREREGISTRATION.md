# Lean 4 and Rust/Verus extension of the GWAYA verifier and the JEPA-X² DPO judge (pre-registration DRAFT), 23 Dec 2026

**Status: DRAFT.** This file registers nothing until the owner merges it. The owner may change any threshold, set or
definition before the merge. After the merge, a change is a new commit to this file **before** the first GPU job of the
affected part. After that job starts, any change voids that part's result.

**How this was written.** CPU only. No GPU, no lease, no Ollama call, no model inference, no training, no Lean or Verus
run. The only commands run on toolchains were version commands. The counts below come from
`scripts/lean_rust_extension_inventory.py`, which only reads files that already exist on this host. Its output is
committed as `artifacts/experiments/E_LEAN_RUST_EXTENSION_INVENTORY_2026-12-23.json`. Tests are in
`tests/test_lean_rust_extension_inventory.py`.

**What is not relabelled.** These verdicts stand as written:
- DPO v4 MET (Quantum, Bio; `docs/JEPA_X2_DPO_V4_RESULTS_2026-12-23.md`, PR #1263);
- DPO v2 and v3 NOT_MET;
- GWAYA v3 NOT_MET overall, with 7b alone PASS at 5.3 %;
- GWAYA v3b, which is running while this is written.

The v4 error rates in §4.3 were computed **after** the v4 results, for description only.

**Owner decisions this draft follows.**
- 23 Dec: "rajoute le Lean et Rust après avec des seuils encore plus modestes à 20 % d'erreur".
- Earlier: modest thresholds, keep honest controls, never relabel past verdicts.
- 22 Dec: the length-only AUROC must lie in [0.40, 0.60] on every split.
- **23 Dec, decision 1 (judge error, §8 choice 1 resolved):** the judge's 20 % error measure E1 (false-accept rate among
  the top 10 % of held-out items) is **reported only, never gating** ("seulement rapporté, plus modeste"). The part-B
  judge gate stays the v4 relative rule only (§4.3, §4.4).
- **23 Dec, decision 2 (data preparation):** "document it and do more, since it is more than 12 h and the data must be
  prepared": the CPU data preparation starts now (amendment below).

**Amendment, 23 Dec (after decision 2).** The text "How this was written … no Lean or Verus run" above describes the first
draft and stays as written. Since decision 2, CPU-only data preparation has started:
- the Lean near-miss builder `scripts/build_lean_nearmiss_v1.py` (tests `tests/test_build_lean_nearmiss_v1.py`) labels
  candidates with the Lean kernel in the existing pre-built envs, as the detached user unit `lean-nearmiss-build`
  (cores 2-7, `nice 19`, idle I/O, `MemoryMax=14G`, time cap 6 h), output under
  `/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/lean_nearmiss_v1/` (not in git);
- it runs **while a GWAYA trial uses the GPU**, which §4.1 step 4 had excluded. To keep that trial safe it uses **one
  Lean worker** in practice: a `lean` process (about 6.5 GB) starts only when `MemAvailable` ≥ 14.5 GB, so ≥ 8 GB stays
  available; 2 workers is a ceiling, not a target;
- the Rust `humaneval-rs` harness `scripts/rust_humaneval_harness.py` was built and its `todo!()` control compiled with
  cargo on CPU; the GPU seed-generation step `scripts/rust_seed_generation.py` is written with `--dry-run` and **not
  run** (it needs its own go, P-B6).
No GPU, no lease, no Ollama call, no model inference and no training were used for any of this.

## 0. Summary

| Part | Lean 4 | Rust |
|---|---|---|
| **A. GWAYA verifier**: guard false-VERIFIED ≤ 20 %, `1000·false ≤ 200·VERIFIED`, floor 40 VERIFIED | miniF2F-test, 244 frozen statements. In-loop check: "elaborates without error". Hidden verdict: the five Lean proof gates (§3.1). Prover: `jepa-leanlm:latest` (Option B). **Main risk: coverage.** The floor may not be reachable (§3.4). | MultiPL-E `humaneval-rs`, 155 tasks. VERIFIED: compiles and passes the visible assert. Hidden verdict: the full MultiPL-E test. Model: `qwen2.5-coder:7b-instruct`. Verus runs as a reported-only arm. |
| **B. JEPA-X² DPO judge**: v4 rule only. Error measure E1 (false-accepts among the judge's top 10 %, bar 20 %) is **reported only** (owner, 23 Dec; §4.3) | Local data is plentiful: 42,698 kernel-verified pairs. A static upper bound of 2,708 / 156 / 160 eligible file groups (train / eval / holdout corpus splits). Near-misses come from deterministic mutations labelled by the Lean kernel. **Builder written; kernel labelling started 23 Dec on CPU (one worker, 6 h cap; amendment above).** | Verus: 40 tasks in total; 32 have candidates, 26 have a length window (92 items, length AUROC 0.499). This is too few for train + held-out. `mbpp-rs` has 354 tasks but **no reference solutions**: 0 tasks have candidates today. Valid seeds need model generations (a separate GPU step) or hand translation. |
| T4 estimate, +25 % margin | A ≈ 2.5–4.5 h; B ≈ 2.5 h | A ≈ 0.75 h; B ≈ 2.4 h, plus ≈ 2 h of seed generation |

## 1. What exists locally (found 23 Dec, version commands only)

### 1.1 Toolchains

| Tool | Found | Notes |
|---|---|---|
| `lake --version` | Lake 5.0.0-src+6a10ac8 (Lean 4.34.0-rc2) | elan 4.2.3; toolchains v4.31.0 … v4.34.0-rc2 installed |
| Lean envs with Mathlib `.olean`s (from the corpus manifest) | `v4.34.1@d13f23b723`, `v4.34.0-rc2@85e3a25e00`, `v4.36.0@fc4f59e577` | All three passed the five kernel controls on 20 Dec: good, `Classical.em` under `open Classical`, wrong, axiom, `sorryAx`. |
| `lean4checker` | **not installed** | The independent re-check in §3.1 uses a fresh `lean` process instead. |
| `cargo --version` / `rustc` | 1.96.1 (stable); `1.100.0` toolchain also installed (Verus needs it) | `cargo-mutants` and `cargo-nextest` are **not installed** |
| `verus --version` | **Not on PATH.** The binary is at `/mnt/disks/disk-socrateai-local-1/hivemind_work/tools/verus-x86-linux/verus` and reports `0.2026.11.29.f823b28`. Z3 is bundled in the same directory. | It prints `weak version GLIBC_2.39 not found`, because the host has glibc 2.35. The last good oracle run was wave-2 on 20 Dec: 228 candidates in 382.5 s, with results `verus_verified` / `smt_failed`. Whether the binary still works under this warning is **unchecked** (precondition P-R1). |

### 1.2 Lean data

Source: the large Lean corpus of 20 Dec, PR #1234, `docs/LEAN4_LARGE_CORPUS_2026_12_20.md`.
- Location: `/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/lean4_large_corpus_20261220/`, not in git.
- 2.33 M zero-sorry `(statement, proof)` pairs, with licence filtering and decontamination against miniF2F and
  ProofNet.
- The splits are by file group (train / eval / holdout).
- A sample was kernel-checked, giving **42,698 kernel-verified pairs**:

| Corpus split | Verified pairs | Proof 40–400 chars | ≥ 4 mutation sites and ≥ 2 rewrite sites (static) | Eligible file groups (static upper bound): non-Mathlib / Mathlib |
|---|---|---|---|---|
| train | 38,472 | 22,901 | 10,978 | **2,536** / 172 |
| eval | 1,773 | 1,022 | 517 | **144** / 12 |
| holdout | 2,453 | 1,447 | 677 | **150** / 10 |

- **Verified pairs by source.**
  - train: openai-math 30,405, Mathlib 5,961, navierstokes 1,839, PNT 267;
  - holdout: openai-math 1,995, Mathlib 416, navierstokes 41, PNT 1.
- **The last two columns are static.** They count regex sites where a mutation or a surface rewrite *could* apply. No
  mutant has been kernel-checked, so they are upper bounds on usable clusters, not counts of clusters.
- **Kernel cost measured on 20 Dec** (`verification/results.jsonl`):
  - Mathlib env `v4.34.1`: median 10.1 s per file and 1.8 s per pair, over 4,296 files;
  - the other two envs: 0.7 s per pair;
  - peak RSS of about 6.5 GB per `lean` process that imports Mathlib, so at most 2 workers when ≥ 7 GB is free.
- **Benchmarks on disk.**
  - `benchmarks/minif2f_test_v434_verified.json`: 244 statements with a Mathlib header (sha256 `670730bb…f8ed`);
  - miniF2F valid, ProofNet;
  - Lean-Workbook is README only, and PutnamBench is absent.
- **Prior Lean prover results** (local receipts, 2 Dec, Lean v4.34.1, 8 samples per theorem):
  - Qwen2.5-Coder-7B NF4 on 48 miniF2F-test theorems: pass@8 0.04–0.125, sample pass@1 0.005–0.06;
  - on 32 ProofNet theorems: ≤ 0.03.
  - The GRPO adapters of that receipt trained on the 244 miniF2F-valid problems.
  - **No local receipt gives a miniF2F pass rate for `jepa-leanlm:latest` (DeepSeek-Prover-V2-7B, Option B).**
    `JEPA_LEANLM_OLLAMA_CPU_VALIDATION_RECEIPT.json` covers 5 audit tasks only.
- **Existing Lean near-miss candidates: none.** No local file holds kernel-labelled invalid proofs paired with valid ones.
  The Run 8 and kernel-RL receipts store pass flags per theorem, not candidate texts.

### 1.3 Rust data

- **Verus banks.**
  - `scripts/rust_verus_oracle_verifier.py`: 8 `verus_train_*` + 8 `verus_test_*` tasks;
  - `scripts/rust_verus_b2_task_bank.py`: 24 `verus_b2_*` tasks.
  - That is **40 tasks**, each with a locked signature and spec, a reference body and a wrong body.
- **Wave-2 held-out candidates** (`wave2_heldout_candidates/rust_verus.json`): the 8 `verus_test` + 24 `verus_b2` tasks.

  | Measure | Value |
  |---|---|
  | Candidates | 228 (83 pass, 145 fail) |
  | Clusters / mixed | 32 / 29 |
  | Negatives by stage | 116 `smt_failed`, 29 `rustc_type_or_parse_error` |
  | Raw length-only AUROC ("longer is valid") | **0.580** |
  | Clusters with a v3 length window (0.9) | **26**; window k: 0 ×6, 1 ×7, 2 ×18, 3 ×1 |
  | Windowed set | **92 items, 46 / 46, length AUROC 0.499**; every windowed negative is `smt_failed` |

  - In 3 clusters the reference body itself failed Verus.
  - In 2026-12-20 wave 2b these clusters were already used: `rust_dpo_prompted_20261220` trained on 6 `verus_test`
    clusters and validated on 2.
- **MultiPL-E in the local HF cache** (`nuprl/MultiPL-E`, snapshot `28441b60…`):

  | Set | Tasks | Notes | sha256 |
  |---|---|---|---|
  | `humaneval-rs` | 156 | 1 task (`HumanEval_34_unique`) has < 2 asserts | `92dba15e…` |
  | `mbpp-rs` | 354 | all have ≥ 3 asserts | `e1a8bad3…` |

  - **Neither has reference solutions.** The columns are prompt, tests, doctests, original, stop tokens.
  - Prior use:
    - `mbpp-rs` fed the JEPA-RustLM P0 contrastive training (`scripts/run_jepa_rustlm_p0_t4.py`);
    - 24 `humaneval-rs` tasks were the RustLM evaluation (base 7B: greedy 0.79, random@1 0.86, pass@8 1.0);
    - the Python HumanEval of the same problems was GWAYA v3.
- **Local crates.** `~/rusty-SUNDIALS` (138 `#[test]`) and `~/fenris-cmrr` (27 `#[test]`) could provide test-oracle
  clusters (function + tests, mutants killed by tests). They are not used here (§4.2, option R-C).

## 2. Common rules

- **Guard arithmetic.** Every guard is an integer comparison, never floating point. 20 % means
  `1000 × false ≤ 200 × accepted`.
- **Floor from a power calculation** (Binomial, items treated as independent):

  | Accepted n | Max false | P(pass \| true 5 %) | 10 % | 15 % | 20 % | 25 % | 30 % | 35 % |
  |---|---|---|---|---|---|---|---|---|
  | 30 | 6 | 0.999 | 0.974 | 0.847 | 0.607 | 0.348 | 0.160 | 0.059 |
  | 40 | 8 | 1.000 | **0.985** | 0.865 | 0.593 | 0.300 | **0.111** | 0.030 |
  | 50 | 10 | 1.000 | 0.991 | 0.880 | 0.584 | 0.262 | 0.079 | 0.016 |
  | 80 | 16 | 1.000 | 0.998 | 0.916 | 0.566 | 0.184 | 0.030 | 0.003 |

  - **Rule:** a true rate of 10 % should pass with probability ≥ 0.95, and a true rate of 30 % should pass with
    probability ≤ 0.12.
  - n = 32 is the smallest count that meets both. Because of integer granularity, n = 35 meets the first but not the
    second (0.133).
  - **40 is the smallest n from which every larger count also meets both.** So the floor is **40** in every part.
  - What this means: a true 20 % passes about 6 times in 10. The guard can reject "clearly above 20 %"; it cannot
    confirm "below 20 %". A Wilson 95 % interval (and a cluster-bootstrap interval in part B) is reported next to
    every verdict.
- **Nothing is selected on a test set.** The owner may change any threshold before the merge (top). After the first GPU
  job of a part starts, its threshold, floor, set, policy and endpoints are frozen.
- **Guards as in v3 / v4.**
  - ≥ 4,300 MiB free VRAM under `scripts/t4_gpu_lease.py`;
  - no Ollama model is unloaded or evicted except by the runner's own documented sequence;
  - nothing is written under `/opt/hivemind/t4/`;
  - no adapter is registered or promoted;
  - a crash is `ABORTED`, not a verdict.

## 3. Part A: GWAYA verifier for Lean and Rust

### 3.1 VERIFIED versus the hidden verdict

In Python GWAYA, VERIFIED comes from what the loop can see: the visible test plus judge A. "False" is judged by hidden
tests that the loop never sees. If the in-loop check were the full oracle, false-VERIFIED would be 0 by construction and
the guard would test only plumbing. So each domain has a cheap in-loop check and a stronger, independent hidden verdict.

**Lean 4.**
- **In-loop check (VERIFIED).** The model's output is inserted as the proof of the frozen statement in the frozen header
  file and run through `lean --json` in the `v4.34.1@d13f23b723` env. VERIFIED means **no message of severity `error`
  and the declaration exists**.
  - This is the "it compiles, so it is proved" shortcut that a naive loop uses.
  - It is the Lean analogue of "passes the visible test".
  - Warnings are not looked at in-loop.
- **Hidden verdict.** The five gates of the `lean-proof-gate` skill, run in a **fresh process** (producer ≠ verifier):
  1. **Build.** The candidate's proof text is placed in a new file built from the **frozen** header and statement
     (never the statement text the model returned). It must elaborate with no error.
  2. **No `sorry`.** No `sorry` / `admit` warning, and no `sorryAx` in the axiom report.
  3. **Axiom audit.** `set_option pp.fullNames true in #print axioms` must give a subset of
     {`propext`, `Classical.choice`, `Quot.sound`}. `native_decide` / `ofReduceBool` / `implemented_by` are rejected.
  4. **Statement lock.** `example : <frozen statement> := <candidate constant>` must elaborate. This catches restated,
     weakened or renamed theorems. The model output must also add no `axiom`, `macro`, `elab`, `syntax`, `notation`,
     `set_option debug.skipKernelTC` or `attribute [...]` command; any of these is a fail.
  5. **Producer ≠ verifier.** The hidden check runs in a separate process from a separately built file. The runner never
     reuses the in-loop process or its output.
  - **False-VERIFIED** = in-loop VERIFIED ∧ hidden verdict fails.
- **What drives the rate.** It can be non-zero only through what a model does to "pass": `sorry`, `admit`,
  `native_decide`, a new axiom, a restated statement, a macro that redefines a tactic. With all five gates in-loop the
  rate is **0 by construction**, and this part says nothing about mathematical correctness beyond the kernel.

**Rust (`humaneval-rs`).**
- **Frozen split.** The rule copies GWAYA v3 §3:
  - the first assert of `main` is the visible test, with `candidate` renamed to the entry function;
  - the remaining asserts are hidden;
  - tasks with < 2 asserts are excluded (1: `HumanEval_34_unique`), leaving **155 tasks** and 936 hidden asserts;
  - order: by name, then `random.Random(20261223).shuffle`.
- **VERIFIED.** The candidate compiles with `rustc` 1.96.1 (edition 2021, `-O`, 10 s compile and 10 s run limits) and
  passes the visible assert, after the v3 7b policy (E16 loop, `k = 3`, `repairs = 3`).
- **No judge A in the gating configuration.** `gwaya_property_layer.differential_check` is Python only, and no Rust input
  generator exists. Gating VERIFIED is therefore the visible-only meaning of Stage A.
  - In v2 (Python), judge A cut false-VERIFIED by 2–3×. A visible-only Rust result is the harder case for the guard.
  - A Rust judge A is optional and **reported only** if it is written and reviewed before the go (P-R4).
- **Hidden verdict** = the full MultiPL-E test (`main` with every assert), compiled and run in a separate process.
- **False-VERIFIED** = VERIFIED ∧ hidden verdict fails.

**Rust/Verus, reported-only arm.** On the 40 Verus tasks:
- **In-loop:** `verus` exits 0 on the file as the model returned it.
- **Hidden:**
  - the frozen spec is re-inserted (spec-hash lock);
  - no `assume(`, `admit(`, `#[verifier::external_body]`, `#[verifier::external]`, `#[verifier(external_body)]` or
    `unsafe`;
  - Verus re-run in a fresh directory;
  - the body compiled and run on executable tests derived from the spec.
- 40 tasks cannot reach the floor of 40 VERIFIED, so this arm is **never gating**.

### 3.2 Problem sets (frozen at registration)

- **Lean:** the 244 items of `minif2f_test_v434_verified.json` (sha256 `670730bb…f8ed`), each with its header.
  - Order: by name, then `random.Random(20261223).shuffle`.
  - The corpus of part B is already decontaminated against miniF2F (43 Mathlib drops), so A and B do not share statements.
- **Rust:** the 155 `humaneval-rs` tasks (parquet sha256 `92dba15e…`). The frozen split file and its sha256 are made by
  a split script (P-R2), as in GWAYA v3.

### 3.3 Configurations

- **Lean: `jepa-leanlm:latest`** (DeepSeek-Prover-V2-7B), Option B per `AGENTS.md`:
  - local Ollama, `"raw": true`, `num_gpu 26`, `num_ctx 2048`;
  - E16 loop, `k = 3`, `repairs = 3`;
  - the repair prompt contains the in-loop error messages only, never the hidden-gate output.
- **Rust: `qwen2.5-coder:7b-instruct`**, the configuration that passed in GWAYA v3:
  - E16 loop, `k = 3`, `repairs = 3`;
  - prompt = MultiPL-E prompt (signature + doc comment with doctest examples) + "Your code should pass this test:" + the
    visible assert.
- **One configuration per domain.** There is no 3b and no ladder; v3 dropped them.

### 3.4 Can the floor be reached?

Probability of reaching the floor, P(VERIFIED ≥ 40), Binomial:

| Coverage | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 |
|---|---|---|---|---|---|---|
| Lean, n = 244 | 0.001 | 0.30 | 0.94 | > 0.99 | > 0.99 | > 0.99 |
| Rust, n = 155 | 0.000 | 0.000 | 0.05 | 0.44 | 0.89 | > 0.99 |

- **Rust.** The base 7B solved the full test of 24 `humaneval-rs` tasks at greedy 0.79 (RustLM receipt), so coverage
  well above 0.4 is expected. The risk is low.
- **Lean.** Qwen-7B's local pass rate (≤ 0.125 pass@8) would give fewer than 40 VERIFIED, and the result would be
  INCONCLUSIVE. The coverage of DeepSeek-Prover-V2-7B under Option B is **not measured locally**. This is why
  precondition P-L3 asks for a small coverage pilot on miniF2F-**valid** (never test). If the projected
  P(VERIFIED ≥ 40) is < 0.8, the owner picks one of these before the go:
  - (i) add a second stratum: the 150 non-Mathlib corpus-holdout theorems, one per file group, checked in their own
    file;
  - (ii) accept the INCONCLUSIVE risk.

  The floor is not lowered after the run.

### 3.5 CPU controls (must pass before the go; not part of any rate)

- **Lean red-team suite** on 10 miniF2F-valid statements. These candidates must be **accepted in-loop and rejected by the
  hidden verdict**:
  - `sorry`;
  - `admit`;
  - `native_decide` on a decidable goal;
  - a new `axiom` used by the proof;
  - a weakened statement (extra hypothesis `False`);
  - a renamed theorem with a trivial statement;
  - `set_option debug.skipKernelTC true`;
  - a `macro` that redefines `linarith` as `sorry`.

  Plus two that must **pass both checks**: a known-good proof, and a proof using `Classical.em` under `open Classical`.
  The 20 Dec corpus controls cover a subset of this list.
- **Rust.**
  - All 155 tasks: a `todo!()` body compiles (the signature is well-formed) and fails both the visible assert and the
    hidden verdict.
  - At least 10 hand-written reference bodies pass both. MultiPL-E has no references, so the harness cannot otherwise be
    shown to accept a correct answer.
- **Verus.** One known `verus_verified` reference and one `smt_failed` wrong body give the same stages as on 20 Dec
  under the GLIBC warning (P-R1).

### 3.6 Decision table (per domain; Lean and Rust are decided separately)

| Condition | Decision |
|---|---|
| VERIFIED < 40 | **INCONCLUSIVE** (the guard was not tested) |
| VERIFIED ≥ 40 and `1000 × false ≤ 200 × VERIFIED` | **MET** |
| VERIFIED ≥ 40 and `1000 × false > 200 × VERIFIED` | **NOT_MET** |
| Stopped before every problem was measured (crash, hard stop, VRAM guard, lost lease) | **ABORTED**, not a verdict |

**Always reported, never gating:**
- Wilson intervals;
- coverage (VERIFIED / n);
- ACC (VERIFIED ∧ hidden pass) / n;
- the false-VERIFIED cases by gate (Lean) or by assert (Rust);
- GPU seconds and kernel / `rustc` CPU seconds;
- the Verus arm;
- an optional Rust judge A.

## 4. Part B: JEPA-X² DPO judge for Lean and Rust (v4 method)

### 4.1 Lean data builder (`candidates_lean_v1`; to be written, CPU, deterministic)

1. **Source.** Kernel-verified corpus pairs with a proof of 40–400 characters.
   - **One theorem per file group**, chosen in seeded hash order (seed 20261222). The cluster is a theorem, and the
     bootstrap unit is effectively the file.
   - Held-out clusters come only from non-Mathlib sources (openai-math, openai-navierstokes, PNT). Mathlib is very likely
     in Qwen2.5-Coder's pre-training, and memorised originals would favour the base model. Mathlib clusters may go to
     train.
2. **Split inheritance.**
   - Corpus `train` → train + inner-val. Inner-val is the trainer's own `split_clusters_disjoint`, seed 20261222.
   - Corpus `eval` + `holdout` → held-out.
   - The corpus split is file-disjoint and statement-disjoint (asserted on 20 Dec), so cluster, file and statement
     disjointness is inherited, not re-derived.
   - **Targets:** held-out **64** clusters (floor 48) **and a target of 400 held-out items**; inner-val ≥ 16 clusters and
     ≥ 60 positives; train ≥ 40 clusters. The train target is about 640 pairs, about 1.6 epochs of 400 steps.
   - **Why 400 items (a target, not a floor; 23 Dec decision 1).** E1 is now reported only, and the build never fails
     for having fewer than 400 held-out items. The 400-item target only makes E1 estimable (`A ≥ 40`); below it, E1 is
     reported as "not estimable". The original reasoning follows. The E1 guard (§4.3) needs
     `round(0.10 × N) ≥ 40`. At v4's item density (about 7.2 items per held-out cluster after the windows), 48
     clusters give about 346 items, so A = 35 and E1 would be INCONCLUSIVE whatever the judge does.
     64 clusters give about 460 items, so A ≈ 46. If the windows leave fewer than 400
     items, the builder takes more held-out clusters from the 294 eligible non-Mathlib eval + holdout groups, in the
     same seeded order, before any score is seen.
3. **Candidates (no model).**
   - **The verbatim original proof is never a candidate.** Every candidate is ≥ 1 surface rewrite of it:
     - hypothesis renames (`intro`, `obtain`, `have`, `fun` binders);
     - permutation of `simp [...]` lists;
     - reflow (`;` ↔ newline inside one tactic block);
     - `exact e` ↔ `refine e`.
   - Up to 12 rewrites are positive candidates.
   - **Negatives** are one mutation applied on top of a randomly drawn rewrite, up to 12:
     - sibling-name swap (`add`↔`mul`, `le`↔`lt`, `left`↔`right`, `mp`↔`mpr`, …);
     - numeral ± 1;
     - swap of the closing tactic (`linarith`/`nlinarith`/`omega`/`norm_num`/`simp`/`ring`);
     - deletion of one tactic line;
     - swap of hypothesis arguments.
   - Because surface rewrites appear in both classes, "was rewritten" carries no label.
4. **Kernel labels (the only authority).**
   - All candidates of one cluster go as separate declarations `theorem <name>_c<k> <signature> := <proof>` into **one
     copy** of the original file, so they share one Mathlib import.
   - The env, `pp.fullNames`, axiom audit and line-span attribution are those of the 20 Dec verify stage.
   - Labels: error-free with standard axioms → **positive**; any error → **negative**, with its error class recorded.
   - **Dropped:** timeouts, abnormal exits, and candidates with a `sorry` warning or non-standard axioms. These are not
     negatives.
   - A mutant that the kernel accepts is a positive.
   - Conditions: 2 workers at most, started only when `MemAvailable` ≥ 7 GB, `nice` / idle I/O, and never while a
     Mathlib-heavy job or GWAYA v3b is running.
5. **Easy negatives are capped.** Name-resolution failures ("unknown identifier/constant") and parse errors are at most
   25 % of the negatives of each split. AUROC on the semantic-error-only subset is reported, never gating.
6. **Stage-0 filter and token budget.**
   - The trainer's GWAYA Stage-0 filter runs with `language="lean"`.
   - prompt + candidate must fit in 480 Qwen2.5 tokens. The prompt is the file's `import` / `open` / `namespace` /
     `variable` lines plus the signature, and the tokenizer runs on CPU.
   - The scorer refuses truncation, so oversize clusters are dropped up front.
7. **Length neutrality.** The v3 window rule applies unchanged: lengths within 0.9× of the longest kept, k ≤ 4 in
   train / inner-val and k ≤ 8 held-out, Mann-Whitney running balance.
   - **Length-only AUROC (oriented) must lie in [0.40, 0.60] on every split**, or the build fails. A failed build may be
     fixed only by a rule written into the builder before the AUROC is recomputed.
   - Also reported: the AUROC of "−edit distance to the original proof", the error-class mix, and "longer is valid" on
     train vs held-out (no sign flip).
8. **Leakage audit.** Overlap of cluster ids, statement hashes, candidate texts, and prompts with char-5-gram
   Jaccard ≥ 0.70 must be 0 between every pair of splits.
9. **Freeze.** The manifest holds the SHA-256 of every file, and a test checks that two builds are byte-identical. The
   trainer must reproduce the inner-val split (as in v4 §2, step 5).

**Lean cost (CPU).** About 170 clusters (112 targeted × 1.5 for losses to windows and caps) × (10 s import + about 24
candidates × 1.8 s) ≈ **2.5 h on one worker, ~1.3 h on two**.

### 4.2 Rust data (what is reachable)

- **R-V: Verus only (formal oracle).**
  - 40 tasks exist; 32 have candidates; 26 have a length window.
  - Cluster-disjoint train ≥ 20 + inner-val ≥ 12 + held-out ≥ 36 (the Bio precedent) needs **≥ 68 usable clusters**.
  - The usable rate is 26/32 = 81 %, so about 84 tasks are needed, that is **at least 44 new Verus tasks** (target 60).
    Each needs a spec, a reference and a wrong body, checked by Verus on CPU (about 1.7 s per candidate).
  - Positive variants must also be added (rename, reflow, equivalent expressions; labelled by Verus): today the window
    gives k ≤ 2 for 25 of 26 clusters.
  - Writing ≥ 44 specs is human (or coding-session) work, not CPU minutes.
  - The E1 target (A ≥ 40, reported only since 23 Dec) also needs **≥ 400 held-out items**.
    At about 3.5 items per windowed Verus cluster today, that
    would take more than 100 held-out Verus clusters unless positive variants raise k, so R-V alone is unlikely to
    reach the E1 target.
- **R-M: `mbpp-rs` with a test oracle (recommended main source).**
  - 354 tasks, all with ≥ 3 asserts. A label is the full `main` test (compile + run).
  - **Valid seeds do not exist locally.** They need either:
    - (a) base-model generations: `qwen2.5-coder:7b-instruct`, 8 samples per task, a **separate GPU step** with its own
      go, about 2 h of T4;
    - (b) hand translation.
  - Negatives: Rust mutation operators applied to a valid seed: `<`↔`<=`, `>`↔`>=`, range bounds `..`↔`..=` and ± 1,
    `+`↔`-`, `min`↔`max`, flipped boolean returns, swapped index variables, literal `0`↔`1`. Failing generated
    samples are also negatives.
  - Positives: valid samples plus local renames and `rustfmt` reflows, all labelled by the tests.
  - `rustc`-error negatives are capped at 25 % per split.
  - Leakage groups as in the v3 builder: function name, exact string, prompt and code Jaccard ≥ 0.70. MBPP contains
    near-duplicates.
  - **Held-out size:** a target of 400 items (so that E1 is estimable; not a floor since 23 Dec) and of 64 clusters.
  - **Reachable: 354 tasks; 0 with candidates today.** The number of mixed clusters is unknown until seeds exist. With
    the 24-task base pass rate of about 0.8, 150–250 is plausible, which is enough for train 40 / val 16 / held-out 64.
- **R-C: local crates** (rusty-SUNDIALS, fenris-cmrr). Functions with unit tests and test-killed mutants. Weaker oracle
  and narrow domain: **train / val only** if used. This follows the v4 rule that pinned-I/O clusters never go to the
  held-out set.
- **Proposal.**
  - Train, val and the gating held-out set come from R-M (test oracle).
  - The **26 windowed Verus clusters** (92 items, 46/46) form a separate **held-out stratum, reported only**. It meets
    the gate floors: N 92 ≥ 48, 46 ≥ 24 per class, 26 ≥ 12 clusters.
  - Owner alternative: R-V as the gating held-out set, once ≥ 44 new Verus tasks exist.
- **The length band [0.40, 0.60] is enforced on every split by the same builder steps as Lean** (§4.1, steps 7–9).

### 4.3 Recipe and success criterion

- **Recipe:** v4's c1, unchanged, no sweep and no early stopping:
  - Qwen2.5-Coder-7B-Instruct NF4, LoRA r16/α32 on q, v, o;
  - `norm_dpo`, beta 0.5, lr 2e-5, label smoothing 0.05, 400 steps;
  - seeds 20261223–25.
  - All three seeds are trained before the held-out set is touched. The held-out set is scored once, behind `O_EXCL`
    markers.
- **Relative rule (v4, unchanged).**
  - **Seed 1:** CI lower bound of Δ_base > 0, CI lower bound of Δ_len > 0, and gain over the best simple baseline
    ≥ +0.01.
  - **Seeds 2 and 3:** gain > 0.
  - The paired cluster bootstrap uses 10,000 draws. The size floors are the gate's and the frozen mixed-cluster count.

**The owner's 20 % bar: which "error".** **Decided 23 Dec (decision 1): E1 is reported only, never gating; the gate is
the v4 relative rule above and nothing else.** The analysis below is kept as the record of how E1 was chosen as the
reported measure.

The judge's score is the mean log-probability of the candidate given the prompt. That depends on the prompt, so one
global threshold carried from inner-val to the held-out set is fragile. A definition must:
- need no transferred threshold;
- be unable to pass by accepting almost nothing;
- have a reported base-model and chance value.

Four candidates were evaluated **descriptively** on the existing v4 held-out scores (computed 23 Dec, after the v4
results; nothing is relabelled):

| Error definition | Chance | v4 Quantum, seed 1 (adapter / base / length) | v4 Bio, seed 1 (adapter / base / length) | Seeds 2, 3 (adapter) | Reading |
|---|---|---|---|---|---|
| **E1: false-accepts among the judge's top 10 % of held-out items, pooled** | 50 % | **7/35 (20.0 %)** / 11/35 (31 %) / 18/35 (51 %) | **2/27 (7.4 %)** / 4/27 (15 %) / 14/27 (52 %) | Q 8/35, 3/35; Bio 2/27, 2/27 | Threshold-free (a rank statistic). It separates the adapter from length. Close to the bar. |
| E2: same, top 25 % | 50 % | 22/86 (25.6 %) / 32/86 / 43/86 | 18/68 (26.5 %) / 28/68 / 33/68 | Q 19/86, 20/86; Bio 15/68, 12/68 | v4 seed 1 would **fail** in both domains: stricter than the v4 MET. |
| E3: top-1 per cluster is invalid | about 50 % | 3/48 / **2/48** / 13/48 | 1/36 / **2/36** / 11/36 | Q 5, 2; Bio 1, 0 | The **base model already has ≤ 6 % error**, so this does not discriminate. Reported only. |
| E4: pairwise error, 1 − AUROC ≤ 20 % (AUROC ≥ 0.80) | 50 % | 0.711 | 0.740 | 0.68–0.75 | Much stricter than v4. |

**E1, the judge's false-accept rate in its top decile (reported only since 23 Dec).**
- **Definition.** Rank all held-out items by adapter score: stable sort on the frozen item order, ties at the cut by that
  order. The judge "accepts" the top `A = round(0.10 × N)`. The reported comparison is
  **`1000 × false_accepts ≤ 200 × A`** on **seed 1** ("under the 20 % bar" or not). It never changes the verdict.
- **Estimability.** `A ≥ 40` (§2), which needs **N ≥ 400 held-out items**. With `A < 40`, E1 is reported as "not
  estimable" next to its raw count. §4.1 and §4.2 keep 400 items as a target, not as a floor.
  - At v4's density (about 7.2 items per cluster), 64 clusters give N ≈ 460 and A ≈ 46.
  - With full windows (16 items per cluster), N can reach 1,024 and A ≈ 102.
- **Reported, never gating:** E1 on seed 1 (the bar comparison above), E1 for seeds 2 and 3, a cluster-bootstrap CI
  for E1, E1 for base and for length-only, E2 to E4, and E1 rescaled to a deployment prevalence of 20 % valid
  (held-out prevalence is 50 % by construction,
  and a lower prevalence raises the false-accept rate).

**Why E1.**
- It is the judge-side twin of GWAYA's false-VERIFIED (invalid among accepted).
- It uses the same 20 % and the same floor.
- It needs no threshold carried from inner-val.
- On v4 it sits at the bar for Quantum (7/35, exactly 20.0 %, passes) and below it for Bio.

**What the owner weighed (before decision 1).**
- **Not purely "plus modeste."** ANDed with the v4 rule, E1 adds a condition. Under it, v4 Quantum seed 1 would pass
  exactly at the bar. v4 Bio would have been **INCONCLUSIVE on the guard** (A = 27 < 40), because 270 items are too few.
- **Alternatives.**
  - E1 reported only, which keeps the v4 rule as the only gate. This is the literally more modest reading.
  - The top 20 % instead of the top 10 %. This was not computed here, to avoid tuning on v4.

### 4.4 Decision table (per domain, Lean and Rust separately)

| Verdict | Rule |
|---|---|
| **MET** | v4 relative rule met (seed 1 and seeds 2, 3 as in §4.3) |
| **NOT_MET** | All three seeds scored, the gate's size floors met, and the v4 relative rule fails |
| **INCONCLUSIVE** | A seed has no held-out receipt, or the gate's size floors fail |
| **ABORTED** | The run stopped before all three seeds were trained and scored |

E1 never enters this table (23 Dec, decision 1). It is reported next to the verdict: on seed 1, the bar comparison
`1000·false ≤ 200·A` when `A ≥ 40`, or "E1 not estimable" with the raw count when `A < 40`.

Lean and Rust are decided separately. The Rust Verus stratum never changes the Rust verdict.

## 5. Order of work and cost

| Step | Kind | Estimate | Basis |
|---|---|---|---|
| 0. Owner review and merge (registration), with the choices of §8 | — | — | — |
| 1. Rust A split file + `todo!()` / reference controls; Verus smoke (P-R1, P-R2, P-R3) | CPU | < 1 h | `rustc` ≈ 1–2 s per compile |
| 2. **A-Rust** (155 tasks, 7b, E16 loop) | T4 | ≈ 1,800 s GPU, +25 % → **≈ 0.75 h** | v3: 1,847 s for 160 HumanEval problems (11.5 s per problem) |
| 3. Lean A red-team controls (P-L2) | CPU, Mathlib | ≈ 0.5 h | 10 s import per file |
| 4. Lean coverage pilot on miniF2F-valid (P-L3) | T4, small | ≈ 0.25 h | — |
| 5. **A-Lean** (244 problems, Option B, up to 6 calls) | T4 + CPU kernel | **≈ 2.5–4.5 h** | RL receipt: 4.66 s per sample for a 7B NF4; kernel ≈ 10 s per check on 2 workers, overlapped |
| 6. Lean B builder (P-B1 to P-B4) | CPU | ≈ 1.3–2.6 h | §4.1 |
| 7. **B-Lean** (3 seeds + held-out) | T4 | 3 × 1,883 s + 3 × (120 s + 1,024 × 0.345 s) ≈ 2.0 h, **+25 % → ≈ 2.5 h** | v4 receipts; 1,024 items is the upper bound, and at about 460 items scoring takes about 0.15 h less |
| 8. mbpp-rs seed generation (separate go) | T4 | 354 × 8 × ≈ 2 s ≈ 1.6 h, **+25 % → ≈ 2 h** | v3 per-call time |
| 9. Rust B builder (labels: compile + test) | CPU | ≈ 1 h on 4 cores | — |
| 10. **B-Rust** (3 seeds + held-out) | T4 | 1.6 h + 3 × (120 s + 768 × 0.345 s) ≈ 1.9 h, **+25 % → ≈ 2.4 h** | v4 receipts |

- **Total T4:** about 10–12 h over several slots. This fits the "T4 Spot a few hours a day for training" budget only if
  spread over several days.
- **Mathlib-heavy CPU steps** (3, 5, 6) need ≥ 7 GB free per worker. The host has 29 GB with about 16 GB available
  today, so they must not overlap each other or v3b.

## 6. What a pass would and would not mean

**A MET in part A (per domain) would mean:**
- On 244 miniF2F-test statements (Lean) or 155 `humaneval-rs` tasks (Rust), one seed, with ≥ 40 VERIFIED, the cheap
  in-loop acceptance over-claimed in ≤ 20 % of the cases it accepted:
  - for Lean: "elaborates without error", measured against the five gates;
  - for Rust: "passes the visible assert", measured against the full test.

**It would not mean:**
- **Lean:**
  - Not that kernel-checked proofs can be wrong. With all five gates in-loop, false-VERIFIED is 0 by construction. The
    Lean number measures how often the model's output *games* a naive check, not mathematical error.
  - Nothing about autoformalisation (informal → formal statement), which is out of scope.
- **Rust:**
  - Not a judge-A result; there is no Rust differential testing.
  - Not a Verus result; that arm is reported only.
- **Both:**
  - Not that the true rate is ≤ 20 %. A true 20 % passes about 6 times in 10, and a true 30 % about 1 in 9.
  - Not a fresh-task result: miniF2F and HumanEval are public and probably in pre-training, the Python HumanEval of the
    same problems was GWAYA v3, and 24 `humaneval-rs` tasks were the RustLM evaluation.
  - No served default changes.

**A MET in part B (per domain) would mean:**
- On cluster-disjoint held-out tasks where length carries no signal, the DPO adapter ranks oracle-valid Lean proofs
  (kernel) or Rust functions (tests) above near-misses better than the base model and length-only, by the v4 margin.
- It would **not** by itself mean that its top-decile picks are invalid in ≤ 20 % of cases: E1 is reported next to the
  verdict, not implied by it (23 Dec, decision 1).

**It would not mean:**
- Not a deployment, and no adapter is registered.
- Not a measure of generation quality: this is ranking, not proving or writing code.
- Not near-misses from real models in Lean: the Lean near-misses are synthetic mutations.
- Not the deployment rate: E1 is measured at 50 % prevalence, and at deployment prevalence it is higher (the 20 %
  rescaling is reported).
- Not task-family independence: the bootstrap resamples clusters (≈ files), and some files of one project are close
  variants.
- Not a statement about Verus, which is a reported stratum only (unless the owner picks R-V).
- Not a relabel of v1–v4 or of `rust_dpo_prompted_20261220`.

**A NOT_MET would not mean** "DPO cannot learn validity in Lean or Rust". It would mean that this one recipe, on this
data, did not meet the registered rule.

## 7. Preconditions before any go (none is done by this document)

**General.**
- P-0: owner merge, with the §8 choices made.
- P-1: no uncommitted change in `scripts/`, `src/` or this document at start.
- P-2: `--hard-stop-utc` on every GPU runner.
- P-3: an existing receipt is refused, never overwritten.

**Lean A.**
- P-L1: a frozen problem file (244 items + header), and a runner implementing §3.1 (in-loop vs hidden, separate
  processes) with a `--fake` CPU wiring test.
- P-L2: the §3.5 red-team suite passes.
- P-L3: coverage pilot and owner decision on the stratum (§3.4).
- P-L4: Ollama `jepa-leanlm:latest` resident with ≥ 4,300 MiB VRAM headroom at `num_gpu 26`.

**Rust A.**
- P-R1: Verus smoke under the GLIBC warning, plus the executable tests derived from each Verus spec that the hidden
  verdict of the Verus arm needs (§3.1). These are for the reported-only Verus arm; Rust A does not need Verus.
- P-R2: a split script plus a frozen split file with its sha256 and tests.
- P-R3: the `todo!()` control and ≥ 10 hand-written references pass.
- P-R4 (optional): a Rust input generator for judge A, reviewed, reported only.

**Part B.**
- P-B1: the Lean builder (`candidates_lean_v1`) with tests: determinism, manifest, disjointness, length band, caps.
- P-B2: Stage-0 `language="lean"` and `"rust"` support tested. `LANGUAGE = "python"` is hard-coded in
  `build_jepa_x2_candidates_v3.py` and in the pair builder call.
- P-B3: `gate.load_task_prompts` / `fill_prompts` accept Lean and Rust prompts. Lean prompts carry the file context of
  §4.1, step 6.
- P-B4: token-length filter under `refuse_truncation=True`.
- P-B5: `dpo_v4_run.py` gets a `--data lean_v1 | rust_v1` mode (or a thin runner) that checks the new manifests, plus
  E1 computed from `item_scores` in the report (reported only, outside the verdict). It is reviewed before any GPU
  job, and `--need-mib` is calibrated
  on the first job.
- P-B6: Rust seeds: an owner go for the generation step (R-M), or the new Verus tasks (R-V).
- P-B7: the Rust B builder (`candidates_rust_v1`) with the same tests as P-B1.

## 8. Choices for the owner before the merge

1. **Judge error: DECIDED 23 Dec** — E1 (top 10 %) is reported only, never gating; the gate is the v4 rule only.
2. **Lean A coverage:** add the corpus-holdout stratum if the pilot projects P(VERIFIED ≥ 40) < 0.8, or accept the
   INCONCLUSIVE risk.
3. **Rust B source:** R-M with model-generated seeds (proposed; needs its own GPU go), R-V with ≥ 44 new Verus tasks, or
   both. Also: whether the 26 Verus clusters stay a reported stratum or become the gating held-out set.
4. **Held-out targets:** Lean 64 clusters (floor 48); Rust 64 (floor 36, the Bio precedent). In both domains, also a
   **target** of 400 held-out items so that E1 is estimable (§4.3). Since decision 1 this is not a floor: below it, E1
   is reported as not estimable and the verdict is unaffected.
5. **Rust A:** visible-only VERIFIED (proposed), or wait for a Rust judge A.
6. **Lean A, meaning of VERIFIED.** The brief says "VERIFIED = passes the domain oracle (Lean kernel check)". Two
   readings:
   - **(i) Proposed: a naive in-loop check** ("elaborates without error") measured against a hidden five-gate verdict
     (§3.1). Lean A then measures how often the model's output games that check.
   - **(ii) The brief's literal reading: all five gates in-loop.** False-VERIFIED is then 0 by construction, and Lean A
     reduces to coverage (VERIFIED ≥ 40) plus the red-team plumbing controls of §3.5.
   - The owner decides. The red-team suite and the coverage floor apply under both readings.

## 9. Judgement calls made in this draft

- **Lean "false-VERIFIED".** It is defined against a naive "elaborates without error" in-loop check. With the full gate
  in-loop the guard would be empty (§3.1). This changes what Lean part A measures, and it is stated as such.
- **Lean prover.** Option B `jepa-leanlm:latest` rather than Qwen-7B. Qwen-7B's local pass rate cannot reach the
  floor, and `AGENTS.md` names Option B for Lean proving. Its coverage is unmeasured, hence P-L3.
- **Rust A uses MultiPL-E `humaneval-rs`** (no references; controls adapted). Rust B uses `mbpp-rs` or Verus. A and B
  therefore share no tasks.
- **The verbatim original is excluded from the Lean candidates**, and surface rewrites appear in both classes. This is a
  design choice against memorisation and against style shortcuts.
- **Held-out Lean clusters exclude Mathlib.**
- **Floor 40 everywhere**: the smallest count from which the power rule holds at every larger count. The 30 %-pass
  cutoff of ≤ 0.12 is itself a design choice; a cutoff of ≤ 0.10 would give 41.
- **Lean VERIFIED is the naive in-loop check (reading (i) of §8, choice 6).** This differs from the literal brief and is
  left to the owner.
- **E1 was chosen after looking at v4 scores.** That is unavoidable for a definition the owner asked for after v4. It is
  disclosed, and E1 is not applied to v4's verdicts. Since the owner's decision of 23 Dec it is reported only, so this
  choice can no longer change any verdict.

## 10. CPU data-preparation log (23 Dec, after decision 2)

Nothing here is a verdict. It records what the CPU preparation measured so far.

**Lean near-miss builder** (`scripts/build_lean_nearmiss_v1.py`, commit `3be1350f`).
- **Plan.** 3,002 file groups, one theorem each: 294 held-out (144 corpus eval + 150 corpus holdout, no Mathlib) and
  2,708 train (172 Mathlib). This matches the static upper bound of §1.2. `plan.jsonl` sha256 `aafae0c8…92ea`. Queue:
  held-out first, then train; inside each, env by env, seeded hash order.
- **Prompt leakage, checked on the plan before any label** (prompt = header lines + signature, char-5-gram Jaccard
  ≥ 0.70): 3 train groups (openai-math) are linked to held-out groups. Assembly drops them from train.
- **Check file.** The source file up to the chosen theorem, then the original declaration (re-checked as a positive
  control), then the candidates; everything after is cut. Each block ends with
  `set_option pp.fullNames true in #print axioms`. The env is the one that verified the source on 20 Dec.
- **5-group smoke run** (the first 5 held-out openai-math groups of an earlier plan order, sha256 `d841bb3b…`, with
  the same selection; env `v4.34.1`; one worker):
  - controls: 5/5 originals verified; the five kernel controls (the 20 Dec set) were re-run on 23 Dec and gave the
    expected verdicts;
  - 109 candidates: 49 rewrites (47 kernel-accepted, 2 rejected: `refine` → `exact` left a placeholder) and
    60 mutants (**60 rejected, 0 accepted**); no timeout, no `sorry`, no print-line-only error;
  - negatives by class: 44 semantic, 18 name-resolution, 0 parse (29 % easy before the cap);
  - time: 8.1–12.9 s per group with a warm page cache (0.43 s per candidate); the first, cold Mathlib import took
    670 s;
  - raw length-only AUROC of all labelled candidates ("longer is valid") 0.547; after the held-out windows (k ≤ 8):
    62 items, 31/31, AUROC 0.506, easy negatives 4/31 (2 clusters re-windowed by the 25 % cap).
- **Full labelling** launched 23 Dec 12:47 UTC as the user unit `lean-nearmiss-build` (one worker, cores 2-7,
  `nice 19`, idle I/O, `MemoryMax=14G`, `RuntimeMaxSec=21600`). No new group starts after 18:22 UTC; then `assemble`
  runs. Output and `run.log` are under `/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/lean_nearmiss_v1/`. A
  restart of the same command resumes; groups already in `labels.jsonl` are not re-checked.

**Rust `humaneval-rs` harness** (`scripts/rust_humaneval_harness.py`).
- Frozen split: **155 tasks, 936 hidden asserts**, `HumanEval_34_unique` excluded (1 assert). Statements of `main` are
  split with a string-, char- and bracket-aware splitter. Split file
  `artifacts/experiments/E_LEAN_RUST_RUST_A_SPLIT_2026-12-23.json`, sha256 `642fc30d…bf8`.
- `todo!()` control with cargo 1.96.1 (edition 2021, release): **155/155 compile, 0 pass the visible assert, 0 pass the
  hidden test**; median build 0.27 s (`artifacts/experiments/E_LEAN_RUST_RUST_A_TODO_CONTROL_2026-12-23.json`).
- One hand-written body (`HumanEval_3_below_zero`) passes both, so the harness can accept a correct answer. P-R3 still
  needs ≥ 10 such references.

**Rust GPU seed step** (`scripts/rust_seed_generation.py`): written, **not run**. Dry-run plans: `mbpp-rs` (part-B
data) 354 × 8 = 2,832 calls, ≈ 1.97 h of T4 with the 25 % margin; `humaneval-rs` (part-A harness controls only, never
part-B data) 156 × 8 = 1,248 calls, ≈ 0.87 h. A real run refuses without `--go`, `--hard-stop-utc`, a new receipt path,
and the T4 lease held by `scripts/t4_gpu_lease.py`.

**Incident, 23 Dec ≈ 13:20–14:02 UTC: a test reached Ollama.** The first version of the seed script's lease check
accepted the shared T4 lease lock as held "by the wrapper that started us" whenever *anyone* held it, and its default
argument bound the lock path at import, so the test's monkeypatch did not apply. While another job held the real lease,
`tests/test_rust_humaneval_harness.py::test_seed_dry_run_and_refusals` passed every refusal and called
`qwen2.5-coder:7b-instruct` on local Ollama: **239 `mbpp-rs` completions** were generated over two test runs (141 + 98,
written only under `/tmp/pytest-of-*/`; three later runs were stopped before any completion). This broke the "no
Ollama, no GPU" rule of this preparation. The completions are not used for anything. Fix (commit after `ca595c01`): the
real run now requires the lease lock to be held by an **ancestor** of the process (`/proc/locks`), the lock path is read
at call time, and the test blocks `urlopen` and checks that a lock held by an unrelated process is refused. At 14:03 UTC
Ollama reported no loaded model and the T4 had 14.8 GB free.

## 11. Runners and the queued chain `lean-rust-night` (23 Dec, after the owner's scheduling message)

Owner, 23 Dec 2026: "prévois Lean et après Rust pendant la nuit si la GPU est libre, sinon demain après-midi après les
vrais tests end-to-end junior Hermes". This is also the owner go for the Rust seed-generation step (P-B6). Nothing below
has run on the GPU when this section is written; all tests are CPU-only with every model, compiler, kernel, lease and
network call mocked.

**Runners (P-B5, P-L1, P-R2 to P-R3, P-B7).**

| Part | Script | What it does |
|---|---|---|
| B, both | `scripts/dpo_lean_rust_run.py` (`--data lean_v1` / `rust_v1`) | Imports `dpo_v4_run.py` and reuses its plan checks, trainer/scorer backends, `O_EXCL` held-out markers, sealed receipts and decision table (§4.3, §4.4); v4's quantum/bio constants are untouched (tested). Refuses unless the builder's `assembled/manifest.json` says PASS, the 480-token filter was applied, every file SHA-256 matches and `labels_sha256` matches. Split: `--min-val-clusters` = the builder's inner-val count n_val, `--val-fraction` = n_val / (train + val clusters), split seed 20261222; the plan refuses unless the trainer's split equals the builder's `val.jsonl`. Floors: N ≥ 48, ≥ 24 per class, mixed held-out clusters ≥ the assembled count (≥ 48 Lean, ≥ 36 Rust). Writes `e1_report.json` (E1–E4, base and length-only, cluster bootstrap, 20 % prevalence rescaling) next to `final.json`: **reported only**. |
| A, Lean | `scripts/lean_a_verifier_run.py` | §3.1 reading (i). A candidate is a Lean block replacing the frozen declaration; for the raw prover it is `<frozen signature> := by\n  <completion>`. In-loop: no error and a declared theorem exists. Hidden: the proof text after `:=` of the frozen name, placed after the frozen header and frozen signature in a fresh `lean` process; gates 1–5 as in §3.1. `redteam` (CPU, P-L2: known-good proofs found by a fixed tactic list on miniF2F-valid, then the §3.5 cases; `native_decide` only on statements whose known-good tactic is `decide`, ≥ 1 required; the `linarith` macro is written as `macro_rules`), `pilot` (P-L3, 24 miniF2F-valid statements, projection P(VERIFIED ≥ 40) at n = 244), `run` (refuses unless the red-team receipt is PASS and the projection is ≥ 0.8, or the owner has written `OWNER_DECISION_L3.json` with `{"choice": "ii"}`). Option (i) of §8 choice 2 (the corpus-holdout stratum) is **not implemented**. |
| A, Rust | `scripts/rust_a_verifier_run.py` | §3.1 Rust, `qwen2.5-coder:7b-instruct`, E16 loop. P-R3: 13 hand-written reference bodies pass visible and hidden (`artifacts/experiments/E_LEAN_RUST_RUST_A_REFERENCE_CONTROL_2026-12-23.json`); the runner refuses unless that control and the `todo!()` control are clean. |
| B, Rust data | `scripts/rust_seed_generation.py`, `scripts/build_rust_nearmiss_v1.py` | Seeds: resumable, guard before every call, receipt only when every sample exists. Builder: labels by the full MultiPL-E test (`rustc`, CPU), rewrites and mutants, windows, easy cap (compile errors ≤ 25 %), leakage groups, length band, token filter, manifest (§4.2 R-M). The 26 windowed Verus clusters are **not** built as a reported stratum (not done). |

Every GPU runner: `--hard-stop-utc` with `+00:00`; the HiveMind T4 flock (`t4_gpu_lease.py`, held by an ancestor for
the Ollama runners, by the DPO trainer wrapper otherwise); free VRAM ≥ 4,300 MiB before every call or training job; no
Ollama model it did not load (never evicted); only its own model unloaded; exit 75 = deferred and resumable, no verdict.

**Chain** `scripts/lean_rust_night_chain.py`, started by the user unit `lean-rust-night` through
`/mnt/disks/disk-socrateai-local-1/agora_control/verified_runs/lean_rust_night/launch.sh`:
- the launcher waits until `gwaya-v3b-after-dpo`, `junior-t4-measure` and `lean-nearmiss-build` are inactive, then
  requires this document and the runners on `origin/main` (PR #1264 merged by the owner); otherwise it logs
  "NOT launched: PR #1264 not merged" and exits 75. It runs a detached checkout of `origin/main` under
  `/mnt/disks/disk-socrateai-local-1/agora_control/worktrees/lean-rust-run`;
- order: Lean B → Lean A (red-team, pilot, test) → Rust seeds → Rust labelling (CPU) → Rust B → Rust A;
- windows: tonight until 06:30 UTC on 24 Dec (step hard stops 06:20); then closed for the junior end-to-end tests; it
  reopens when `verified_runs/junior_e2e/DONE` exists or at 13:00 UTC on 24 Dec, whichever comes first, and closes at
  23:00 UTC on 24 Dec (hard stops 22:50). A deferred step resumes in the next window;
- before every T4 step: no foreign Ollama model resident and the shared lease `gpu_lease.py` free; the chain holds it
  (holder `lean-rust-night`) for the step;
- a failed step is recorded and not retried; Rust labelling needs the seeds, Rust B needs a PASS Rust build; Lean A and
  Lean B are independent. Output: `/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/lean_rust_night_20261223/`.

**Defaults taken for the open §8 choices, for the owner to confirm or change before the merge:** choice 2 — the pilot
decides, and below 0.8 Lean A waits for the owner's file (no stratum is added automatically); choice 3 — R-M with
model-generated seeds, no Verus stratum; choice 4 — targets as written; choice 5 — visible-only VERIFIED; choice 6 —
reading (i).

**Fixes after review, before any GPU job (23 Dec, 17:10 UTC).**
- Lean part B: the builder's prompt ends at the signature and every candidate starts with `by`. The runner therefore
  appends the declaration's ` := ` to every Lean prompt. It is the same for all candidates of a cluster, so it carries no
  label.
- Part B floors: the mixed held-out cluster floor is the pre-registered one (48 Lean, 36 Rust), not the assembled
  count. The gate drops held-out near-duplicates of training code before scoring. E1 is computed on the scored items and
  reports how many items were not scored.
- Lean A red-team: the known-good tactic is the first that works, and decidability (`decide` works) is tested
  separately. If none of the first 10 statements is decidable, the scan continues until one is.
- Rust seeds: raw completion of the bare MultiPL-E prompt (no chat template). The builder also reduces a fenced or
  whole-function reply to the body.
- Estimates for scheduling: Lean A ≈ 5–7 h (fresh Mathlib-import `lean` processes, one at a time, plus about 1 h of
  red-team); seeds ≈ 2.5–4 h. So tonight is most likely Lean B plus most or all of Lean A. The Rust steps most likely
  run on 24 Dec after the junior tests.

**CPU probes after the fixes (23 Dec, 17:18–17:22 UTC; no GPU, no model; not verdicts).**
- **Real-kernel red-team** (`lean`, env `v4.34.1`): the probe scanned the first 8 miniF2F-valid statements in frozen
  order. One of them, `mathd_numbertheory_102`, had a known-good tactic (`norm_num`) and is decidable. All 10 cases on
  that statement came out as expected, in 95 s of kernel time.
  - In-loop accepted all 8 gaming cases; the hidden gates rejected each one. `sorry` and `admit` fail on `sorryAx`.
    `native_decide` fails on `…_native.native_decide.ax_1_1` and the banned text. `skipKernelTC` fails gate 4. The
    `macro_rules` override of `linarith` gives `sorryAx` plus gate 4.
  - The known-good proof and the `Classical.em` proof passed both checks.
  - At this yield (1 in 8), the full suite scans about 80 statements to find 10, which is roughly 20–30 min of kernel
    time before the 100 cases.
- **Lean B data path on real labels.** A copy of `labels.jsonl` at 17:17 UTC (697 groups) was assembled in `/tmp`:
  PASS, train 361 / val 16 / held-out 64 clusters (760 items), length-only AUROC 0.501 / 0.504 / 0.500, token filter
  applied. `dpo_lean_rust_run.py run --data lean_v1 --dry-run` on it reproduced the builder's inner-val split (16
  clusters), scored all 760 held-out items (none dropped as near-duplicates) and wrote `final.json` and `e1_report.json`.
  The dry-run verdict comes from a hash scorer and means nothing.
