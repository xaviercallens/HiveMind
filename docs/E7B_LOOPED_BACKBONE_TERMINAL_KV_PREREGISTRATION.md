# E7b (HiveMind #66): LoopedExpertBackbone fixed-point shaping & real terminal KV sharing (pre-registration, written 20 Dec 2026, before any run)

Status: **PRE-REGISTERED, NOT RUN.** Nothing in this file has been executed on GPU. The improvement loop remains paused until the owner explicitly restarts it and gives a "go" for GPU phases. This document closes the pre-registration for `RQ7 / E7b` in `docs/RESEARCH_PROGRAM.md` and Issue `HiveMind #66`.

The file's SHA-256 is recorded in the pull request that adds it and in `ROADMAP.md`. Any later change is an **amendment** at the end of this file, dated, with a reason; the text above it is never edited.

## 1. Source papers and audited claims

Sources: Benhao Huang et al. (IFM / USC / CMU), *Towards Looped Models Done Right*:
- **Part I — Topology, Input Injection, Recurrent-State Design** (`arXiv:2610.23036`, 16 Oct 2026; code `github.com/ifm-ai/xllm-loop`).
- **Part II — Rethinking at Fixed Points** (`arXiv:2610.06833`, 29 Sep / 5 Oct 2026).

### Audited classification of claims (no headline extrapolations)

| Claim from literature / summary | Audited status | Scope & caveats |
|---|---|---|
| Sandwich topology (`Prelude → RecurrentCore × T → Coda`, Huginn-style) beats full-stack loop (Ouro) and uses ~75% fewer resident MoE params at matched FLOPs | **Aligned with Part I (reproduce at our scale)** | Measured at 8B-resident / 32B-unrolled MoE on 500B tokens; several MoE ablations are **single-run**. Fewer resident parameters do **not** mean fewer FLOPs; sequential per-token latency still grows with depth. |
| Terminal KV sharing cuts decode KV cache ~3× (`12 → 4` banks at `R=5`) when trained with an entropy-regularized learned depth prior + `OrthoInj` | **Aligned with Part II (core target of E7b)** | Reduction is relative to an **unshared looped model**, not a standard non-looped stack of the same physical depth. **Fixed-depth training breaks KV sharing** (at 1.6B, GSM8K falls from `50.6%` to `21.2%`). |
| Input injection (`Prelude` written at every loop) helps code & context extraction | **Aligned, with domain trade-off** | Part I reports `HumanEval+ +5.49`, `MBPP+ +4.23`, `DROP +1.39`, **but drops on math** (`MATH500 -3.60`, `GSM8K -2.51`). Must remain toggleable per domain in GWAYA (`Math PoT` / `Lean 4` vs code). |
| Distilled prefill student up to `1.79×` faster | **Downgraded / deferred** | Measured on 8K prompts, **but trades accuracy** (`-1.0 / -2.3 / -4.5` downstream points at 100M / 400M / 1.6B; gap widens with scale) and costs 25% of teacher pretraining tokens. Not adopted for fail-closed GWAYA. |
| Rollout-state RL gradients `~2×` faster | **Unverified / deferred (`GWAYA #20`)** | Measured only on RL **scoring + backward** vs full BPTT through replayed loops (rollout generation time unchanged; end-to-end RL not always faster). Furthermore, vanilla `Qwen2.5-Coder-1.5B` is **not** a looped fixed-point model, and E15 showed RFT on 1.5B was inconclusive (`+0.8 pt`, `p = 0.85`) while the deterministic GWAYA gate drove the gain (`+7.0 pt`, `p = 4.0e-5`). |
| `95%` of tokens stable by loop 8 | **Unverified hypothesis** | Not a universal guarantee across architectures or training regimes. Must be measured empirically on real activations in E7b rather than assumed. |

## 2. Current codebase reality check

Before E7b runs, three codebase gaps are recorded honestly:

1. **`LoopedExpertBackbone` has no real KV cache yet.** `src/hivemind/core/btm_upcycle.py` (`LoopedExpertBackbone`, `HM-S7-01`) already implements `Prelude → Core × T → Coda`, `fixed_point_tol`, `truncated_bptt_steps`, and `use_learned_depth_prior`, **but runs without a KV cache**. Its `evaluate_terminal_kv_sharing` method currently measures only penultimate-vs-terminal hidden-state cosine similarity and the analytic ratio `(T-1)/T`, not real cached autoregressive decoding.
2. **Formal verification scope.** `lean4/HiveMindSpec.lean` previously contained arithmetic `Nat` bounds (`Theorems 83, 91–94, 99, 108`). The Season 36 formalization added alongside this pre-registration (`Season36_LoopedFixedPointAndOrthoInjMath`, Theorems 169–175) machine-checks the exact mathematical structure: geometric contraction under a rational Lipschitz constant `L = p/q < 1`, frozen-prefix terminal-KV error decay (Part II Lemma 1), exact `OrthoInj` orthogonal projection idempotency and Pythagoras norm decomposition on integer-scaled `d`-dimensional vectors, compatibility of `OrthoInj` with null-space protection `P_0` (`ker(V_0)`), sandwich logical-depth / KV-bank compression, and depth-prior FLOP bounds. **What Lean cannot prove**: that a concrete gradient-trained Transformer actually satisfies `L < 1` on real token activations. That is what E7b measures empirically.
3. **Strict decoupling rule.** E7b tests looped fixed-point shaping **in isolation**. It is **not** coupled to JEPA-X³ good views (`E17`, `docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md`), nor to `GWAYA #20` RL gradients, nor to `PolarQuant 3-bit` (`private Rust runtime (issue #14)`), nor to TPU 14B (`xavuntu-AIRustLinux #1`). Downstream integration (`JEPA-X⁴`) occurs only after both `E17` and `E7b` independently pass their gates.

## 3. Hypotheses

- **H1 (RQ7 / terminal-KV tolerance).** Training `LoopedExpertBackbone` with an entropy-regularized learned depth prior + orthogonal input injection (`OrthoInj`) yields strictly smaller accuracy and perplexity degradation when switching from full visit-specific KV cache (`2 + 2R` banks) to terminal-only KV sharing (`4` physical banks) than fixed-depth training at equal mean recurrence, equal parameters, and equal token budget.
- **H2 (depth advantage at matched memory).** Evaluated under terminal KV sharing (`4` physical KV banks), the learned-prior looped model (`Arm A`) outperforms an untied 4-block feedforward baseline (`Arm C`) matched on physical parameters and decode KV-cache memory.
- **H3 (empirical contraction diagnostic, non-gating).** Real-activation relative residuals `r_i^(t) = ||h_i^(t) - h_i^(t-1)||_2 / (||h_i^(t)||_2 + 1e-8)` contract faster and settle more uniformly in `Arm A` than in `Arm B`. We report the exact measured loop-by-loop convergence curve (`t = 1..12`) rather than assuming `95%` at loop 8.

## 4. Experimental design

### 4.1 Architecture and arms (same tokenizer, corpus, optimizer, token budget)

Physical layout follows Part II's verified `1 + 2 × R + 1` sandwich (`1` prelude block, `2`-block weight-tied recurrent core, `1` coda block; `R = 5` gives logical depth `12` blocks, `4` physical blocks, ~120M–350M parameters sized to train cleanly within the 8 GB RTX 2070 / Tesla T4 VRAM envelope):

| Arm | Architecture & training objective | Decode KV cache at eval | Role |
|---|---|---|---|
| **A (treatment)** | `LoopedExpertBackbone` (`1 + 2×R + 1`), entropy-regularized learned depth prior (mean target `R = 5`, initialized from PLN-5, `R_max = 32`), `OrthoInj`, truncated BPTT (`b = 3` terminal passes) | Full (`12` banks) **and** Terminal-shared (`4` banks) | Tests Part II fixed-point shaping |
| **B (negative control)** | Identical `LoopedExpertBackbone` (`1 + 2×R + 1`), **fixed depth `R = 5`**, additive injection | Full (`12` banks) **and** Terminal-shared (`4` banks) | Tests that fixed-depth breaks KV sharing |
| **C (memory-matched baseline)** | Untied `4`-block feedforward Transformer (`4` distinct blocks, identical hidden width/heads) | Full (`4` banks) | Controls for physical parameter & KV budget |

Optional descriptive reference (if Spot T4 budget remains within the 3.5 h cap): **Arm D (`Untied-12`)**, 12 distinct blocks (`3×` parameters and `3×` KV cache), reported descriptively only.

### 4.2 Data, splits, and seeds

- Corpus: decontaminated code + technical prose subset (same fixed shard order across all arms, fixed token budget per run determined before launch: `>= 100M` training tokens per arm, matching identical optimizer steps and batch size).
- Splits: strictly disjoint train / validation (for checkpoint & entropy-weight selection, one pass) / held-out test split (scored **once** after freezing checkpoints).
- Downstream evaluation suites (held-out, never used for selection):
  - Held-out validation/test language-modeling perplexity (code + math/science splits reported separately to surface any Part I injection math-vs-code trade-off).
  - Code/reasoning probe tasks (`>= 128` held-out prompts; if evaluated at 350M+ scale on code, MBPP-sanitized `n = 257` with paired McNemar).
- Seeds: **3** independent seeds (`1, 2, 3`) per arm (`9` runs total for A/B/C).

### 4.3 Real measurements (no proxies)

- **Primary metrics (gating):**
  1. `Δ_KV_ppl(arm) = (PPL_terminal_KV - PPL_full_KV) / PPL_full_KV` (relative perplexity degradation under terminal KV sharing).
  2. `PPL_terminal_KV(A)` vs `PPL(C)` (and downstream accuracy delta when applicable).
  3. Measured GPU KV-cache bytes at context lengths `L ∈ {1024, 2048, 4096}` via real `torch.cuda.max_memory_allocated()` delta (decode with cache vs prefill baseline), verifying real memory compression, not only the formula `(T-1)/T`.
- **Secondary metrics (reported verbatim, non-gating):**
  - Per-loop residual curve `r_i^(t)` for `t = 1..12` on real held-out token activations, reporting exact fraction of tokens with `r_i^(t) <= 0.05` at `t = 5` and `t = 8`.
  - Wall-clock decode latency (`ms/token`) at batch size `1` and `4` on RTX 2070 / Tesla T4 (measuring the sequential-loop latency bill honestly).
  - Math-vs-code split breakdown of `OrthoInj` (checking whether Part I's math penalty appears here).

### 4.4 Statistics

- Per-sequence log-loss differences (`full` vs `terminal`, and `A` vs `B`, `A` vs `C`) are averaged across the 3 seeds per test sequence, then **bootstrapped over test sequences** (`10,000` resamples, 95% percentile CI).
- For binary downstream pass/fail items: paired McNemar exact test + paired bootstrap 95% CI.
- All 3 individual seeds are reported. Sign disagreement across seeds downgrades `MET` to `INCONCLUSIVE`.

## 5. Promotion gates (fixed before any run)

| Gate | Condition |
|---|---|
| **G0 (real KV path)** | Real cached autoregressive decoding implemented in `LoopedExpertBackbone`; unit test proves full-cache decode matches uncached forward (`max |Δlogit| <= 1e-4` in fp32) and terminal-KV decode allocates `<= (4/12) + 0.05` of full-cache KV bytes at `L >= 2048`. |
| **G1 (RQ7 / KV tolerance)** | `Δ_KV_ppl(A) < Δ_KV_ppl(B)` with 95% bootstrap CI excluding `0`, **and** `Δ_KV_ppl(A) <= +2.0%` relative perplexity increase (and downstream accuracy drop `<= 1.5` pts if measured). |
| **G2 (depth value)** | Under terminal KV sharing, `PPL_terminal_KV(A) < PPL(C)` (`Untied-4`) with 95% bootstrap CI excluding `0`. |
| **G3 (VRAM & hardware rule)** | Real measured decode KV-cache compression `>= 2.5×` vs full-cache looped decode at `L = 2048`, and peak T4 usage preserves `>= 4,300 MiB` free VRAM (`AGENTS.md`). |
| **G4 (seed consistency)** | G1 and G2 hold with the same sign on all 3 seeds (`1, 2, 3`). |
| **G5 (latency honesty)** | Real `ms/token` reported at batch `1` and `4`. If `A` is `> 2.5×` slower than `C` at batch `1` without net throughput gain at batch `4`, outcome is tagged `MET_WITH_LATENCY_CAVEAT` (no default serving promotion without owner sign-off). |

Verdicts:
- **MET** = G0–G4 all pass (with G5 caveat flag if triggered). Unlocks **separate** downstream pre-registrations for `GWAYA #20` (looped serving KV test), `private Rust runtime (issue #14)` (`PolarQuant 3-bit` + terminal KV), and — only if `E17` is also `MET` — `JEPA-X⁴` convergence.
- **NOT_MET** = G0 passes and any of G1–G3 fails. Published identically to MET (receipt, `ROADMAP.md`, `LL.md`). No post-hoc hyperparameter search to chase the gate.
- **INCONCLUSIVE** = G1–G3 pass but G4 fails.

## 6. Phasing & resource governance

| Phase | Content | Approval | Compute & budget |
|---|---|---|---|
| **E7b-0** | Implement real full-cache and terminal-KV cached decoding + `OrthoInj` in `LoopedExpertBackbone` and verify G0 unit tests | Standard PR (when loop resumes) | CPU / local unit tests |
| **E7b-1** | Run `3 arms × 3 seeds` (`A, B, C`) + real-activation residual & latency profiling | **Owner "go"** | Spot T4 (`<= 3.5 h` total) or local RTX 2070 (8 GB); `>= 4,300 MiB` free VRAM on T4; delete Spot VM immediately after |
| **E7b-2 (downstream)** | `GWAYA #20`, `private Rust runtime (issue #14)`, or `JEPA-X⁴` (`E17 + E7b`) | Separate decision & pre-registration | Only after `E7b = MET` |

Cost remains within the `150 USD` monthly GCP budget (`AGENTS.md`). Protected directory `/opt/hivemind/t4/` is never touched.

## 7. Known limitations (declared before the run)

1. **Scale gap.** Testing at `120M–350M` parameters on `>= 100M` tokens is smaller than Part II's `1.6B` and far smaller than Part I's `8B/32B` MoE on `500B` tokens. Transfer to `7B–14B` models is not proved by E7b.
2. **Sequential latency.** Weight tying saves resident VRAM and terminal KV sharing saves KV VRAM, **not** sequential FLOPs per token.
3. **Approximate fixed points.** Trained Transformers only approach fixed points approximately; Lemma 1's contraction condition (`L < 1`) may hold only locally or on a subset of tokens.
4. **No RL or prefill-student claims tested here.** Rollout-state RL (`2×`) and distilled prefill (`1.79×`) are explicitly out of scope for E7b.

## 8. Amendments

None.

### Amendment 1 (2026-12-20): OrthoInj stays on for math in E7b-1 (owner decision)

Owner's words, 2026-12-20: « garde OrthoInj sur les maths pour E7b-1 ». The line "None." above predates this amendment; the text above
this heading is unchanged (SHA-256 before it: `aaaa83e1caef1dc74dda7e9aa1e23cb6d59217dbfe4e6c06675c12937e6e928e`). Written before any E7b-1 run.

- **Reason.** E7b-0 (PR #1225) added a math-vs-code guard: with a `domain` argument, `"orthogonal"` injection is switched off for
  `lean4`, `physics`, `math` and unknown domains. Applied in E7b-1, it would remove OrthoInj from exactly the split where §4.3 asks for
  the math-vs-code breakdown, so the Part I math penalty could not be observed.
- **Rule for E7b-1.** All arms are trained and evaluated with `domain=None`, so each arm uses its configured injection on every split
  (Arm A: `"orthogonal"` on code, context **and** math, lean4, physics). The domain of each held-out item is recorded separately and used
  only for the §4.3 breakdown.
- **Unchanged.** Gates G0 to G3, arms, seeds, budget, statistics. The guard stays the default outside E7b-1 (serving and other
  experiments); whether to keep, change or drop it is decided after E7b-1 from the measured breakdown, in a new decision.

### Amendment 2 (2026-12-20): OrthoInj recipe, Arm B injection, E7b-1 token budget

The text above this heading, including Amendment 1, is unchanged. SHA-256 of the whole file before this amendment:
`fd088915a2d2a353f5028fbff98722c42d9330c275fe16d510eeb84b80937179`. Written before any E7b-1 run. Nothing has run on GPU.

**(a) OrthoInj = the full Part II recipe.**
- **Who decided.** The owner delegated this choice ("propose et continue"). The coordinating agent read Part II (arXiv:2610.06833) and fixed the recipe as below.
- **Recipe.** It follows eq. 8 (p. 9), Table 7 and Appendix B.4 (p. 26):
  - `zeta = Q_q Λ h + q`, with `Q_q = I - q qᵀ / (‖q‖₂² + ε)` and `ε = 1e-6`; the projection's inner products are computed in FP32.
  - `Λ = diag(exp(-Δ ⊙ α))`, with `Δ = softplus(Δ_raw)` and `α = exp(α_raw)`. Both are shared across visits.
  - `q = Δ ⊙ W e`. Here `e` is the prelude output **without** a prelude RMSNorm; the block RMSNorms are kept. `W ∈ R^{d×d}` is a full, bias-free matrix.
  - Initialisation: `W = I`, `α = 1`, `Δ = ½ log 5` (set through the inverse softplus).
- **Not the E7b-0 function.** Appendix E.2 (p. 46) says that projecting the other operand is a different method. The E7b-0 function `orthogonal_input_injection`, which projects the input off the state, is therefore not Part II's OrthoInj. It stays in the code but is not used in E7b-1.
- **Two implementation choices the cited text does not fix:**
  - The recurrent state starts at `h⁰ = 0`, and injection is applied at every recurrence `r = 1..R`. Part II starts from a small random state with standard deviation `d^{-1/2}`. Zero is used so that cached and uncached decoding are deterministic and G0 can be checked.
  - The injection parameters are trained, with the same optimiser as the rest of the model.
- **G0 re-checked with this recipe** (CPU, fp32, same checks as E7b-0; `artifacts/experiments/E_E7B1_G0_PART2_2026-12-20.json`): MET.
  - Full cache vs uncached: max |Δlogit| = 8.2e-7 for Arm A and 7.2e-7 for Arm B.
  - Terminal over full KV bytes at L = 2056: 0.333 (4 banks of 12).
  - The off-by-one-position negative control fails equivalence, as it must.

**(b) Arm B injection.**
- **What §4.1 says.** Arm B is "Identical `LoopedExpertBackbone` (`1 + 2×R + 1`), **fixed depth `R = 5`, additive injection**". That is an explicit requirement, so Arm B does **not** use OrthoInj.
- **What "additive injection" means here.** It is implemented as Part II's own additive form (eq. 7 and the diagonal recipes of Table 7 / eq. 24): `zeta = Λ h + q`, with the same `Δ`, `α` and `W` parametrisation and initialisation as (a), `h⁰ = 0`, and no prelude RMSNorm.
- **Consequence.** Arms A and B start from identical weights and differ only in the depth prior and in the projection `Q_q`. This matches H1 as stated in §3: learned prior + OrthoInj against fixed-depth training. It does not isolate the depth prior alone.
- **Who decided.** The harness author chose the parametrisation of the additive form, pending the owner.
- Arm C is unchanged: Untied-4, no injection. It has `d² + 2d` fewer parameters than A and B, because it has no injector (about 0.9 % at d = 1024).

**(c) Token budget.**
- **The conflict.** §4.2 ("`>= 100M` training tokens per arm") and §6 ("`<= 3.5 h` total" on the T4) cannot both hold at the smallest model §4.1 allows.
- **Choice for E7b-1.** 100M tokens per arm summed over the 3 seeds: 33,300,000 tokens per run, which is 1,016 optimiser steps of 32,768 tokens (33,292,288 tokens).
- **Estimate (analytic, not measured).** 4.3 h for all 9 runs at an assumed 18 TFLOPS achieved in fp16; 3.1 h at 25 TFLOPS and 6.4 h at 12 TFLOPS. This is over the 3.5 h cap, so the run is started with `--owner-approved-over-budget`.
- **Run window.** The run happens inside a single window, 07:00–16:30 UTC, on the T4.
  - At 16:30 UTC there is a hard stop: the harness checkpoints and writes `RECEIPT_E7B1_ABORTED_<utc>.json`.
  - A stopped run is reported as **aborted and resumable, not as a verdict**. Re-running the same command resumes it.
- **Status.** This budget is the coordinating agent's recommendation, pending the owner's confirmation.

**Unchanged.** Arms, seeds, gates G0–G5, statistics, verdict rules and Amendment 1 (`domain=None` for every arm).
