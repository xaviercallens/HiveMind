# E7b-1 harness: choices that need owner confirmation (20 Dec 2026)

Harness: `src/hivemind/core/e7b1_harness.py`, `src/hivemind/core/e7b1_corpus.py`, `scripts/e7b1_run.py`.
Pre-registration: `docs/E7B_LOOPED_BACKBONE_TERMINAL_KV_PREREGISTRATION.md` (§4–6, Amendments 1 and 2). This PR only
appends Amendment 2; the text above it is unchanged.

**Amendment 2 settles three items below:** OrthoInj = the Part II eq. 8 full recipe (O-8), Arm B's additive injection
(O-7), and the token budget of 33.3M tokens per run in a 07:00–16:30 UTC window (O-1). The budget is still pending the owner.

**Status: not run on GPU.** Only the CPU smoke and CPU unit tests have run. A GPU run needs the owner's "go" (§6).

The pre-registration does not fix the items below. For each one the harness takes the smallest choice consistent with the
text, and the choice is a field of `HarnessConfig`, so changing it changes the config SHA-256 recorded in every receipt.

## O-1. Token budget: the pre-registration contradicts itself (Amendment 2 recommends 33.3M per run, pending the owner)

§4.2 asks for "`>= 100M` training tokens per arm". §6 caps E7b-1 at "`<= 3.5 h` total" on a Spot T4. At the smallest
model §4.1 allows (O-2), the two cannot both hold:

| tokens per run | steps (32,768 tok/step) | 9 runs at 12 TFLOPS | at 18 TFLOPS (central) | at 25 TFLOPS |
|---|---|---|---|---|
| 100M (reading "per arm" = per run) | 3,051 | 19.2 h | **12.8 h** | 9.2 h |
| **33.3M (reading "per arm" = summed over 3 seeds; Amendment 2)** | 1,016 | 6.4 h | **4.3 h** | 3.1 h |
| 27M (what fits 3.5 h at 18 TFLOPS) | 823 | 5.2 h | **3.5 h** | 2.5 h |

(Figures include the Part II injector matmul `W e` once per recurrence, added with Amendment 2.)

So the harness has **no default token budget for a GPU run**: `run` requires `--tokens-per-run`. It also refuses to start
when the central estimate is over `--max-estimated-hours` (default 3.5), unless `--owner-approved-over-budget` is passed.
The owner chooses one of:
- (a) 100M per run and a larger time cap (~9–19 h T4, or the local RTX 2070, which §6 lists with no hour cap); this needs an amendment;
- (b) 100M per arm summed over seeds (33.3M per run, ~4.3 h); this needs an amendment, because it is still over 3.5 h at the central estimate. **Amendment 2 recommends (b)**, run with `--owner-approved-over-budget --window-utc 07:00-16:30`. At 16:30 UTC the harness checkpoints and writes `RECEIPT_E7B1_ABORTED_<utc>.json` (aborted, resumable, no verdict);
- (c) fit 3.5 h (~27M per run); this breaks §4.2's ">= 100M", so it also needs an amendment.

The estimate is an analytic FLOP count, not a measurement. Assumptions:
- matmul and attention FLOPs at 2 per MAC; backward = 2× forward for the layers inside the BPTT window;
- Arm A's mean depth is 5 (the budget term holds E[R] at R̄ = 5);
- achieved fp16 throughput is 12 / 18 / 25 TFLOPS out of the T4's 65 TFLOPS peak;
- evaluation and profiling add 5 %;
- no measured T4 throughput exists yet.

Per-token cost: 1.04 GFLOP for A and B, 0.55 GFLOP for C. Run `scripts/e7b1_run.py plan --tokens-per-run N` for any N.

## O-2. Model size

- §4.1 allows "~120M–350M parameters". The harness uses the smallest:
  - Qwen2 blocks, hidden 1024, 16 heads, MHA (16 KV heads), SwiGLU 3072;
  - separate input and output embeddings (as in Part II App. B.1).
  - Result: **121.13M total for A and B, 120.08M for C**. The difference is the Part II injector (`W`, `Δ_raw`, `α_raw`: d² + 2d ≈ 1.05M), which C (Untied-4, no injection) does not have. Non-embedding: 55.6M for A and B, 54.5M for C.
- If "parameters" means non-embedding parameters, the model must grow: hidden ~1536 would give ~120M non-embedding. The time in O-1 then grows by about 2×.
- Not checked on a GPU: whether micro-batch 8 × 1024 fits under the 4,300 MiB headroom. If it does not, lower `micro_batch` and raise `grad_accum`. Tokens per step stay the same, but the config hash changes.

## O-3. Tokenizer

TinyLlama v1.1 (Llama-2 SentencePiece, 32,000 tokens), cached locally. The same tokenizer is used for every arm. It was
chosen because a 151k vocabulary (Qwen2.5) would put most of a 120M model into embeddings.

## O-4. Corpus ("decontaminated code + technical prose", §4.2)

Only local Hugging Face caches are used; nothing is downloaded.

| Domain | Source | Share of training tokens |
|---|---|---|
| code | `codeparrot/codeparrot-clean-valid`, Python | 50 % |
| math | `AI-MO/NuminaMath-CoT`, train shard 0 of 5 | 25 % |
| prose | `ccdv/arxiv-summarization` articles | 25 % |

Processing:
- Exact duplicates are removed.
- Split is at document level: SHA-256 bucket gives 2 % test, 1 % val, the rest train.
- Training documents are dropped if they share any whitespace 13-gram with a val or test document.
- The training stream is one shuffled stream (seed 0), identical for every arm and seed.
- Held-out set: 128 test sequences and 64 val sequences of 1,024 tokens per domain.
- `manifest.json` records SHA-256 hashes for all inputs and outputs.

Measured on the corpus built 20 Dec 2026 (CPU, 12 min 43 s, 2.6 GB RSS; `manifest.json` SHA-256
`4291a55a54749a38c3b8b234eeb3c8085442984696048b3b10e9e5d1f8e4a71a`, 100,009,477 training tokens):

| Domain | docs read | train docs removed by 13-gram filter | train tokens used | test / val sequences |
|---|---|---|---|---|
| code | 61,373 | 19,366 of 59,472 (33 %) | 50,003,592 | 128 / 64 |
| math | 171,899 | 13,961 of 166,190 (8 %) | 25,000,182 | 128 / 64 |
| prose | 12,876 | 3,578 of 12,471 (29 %) | 25,005,703 | 128 / 64 |

The large code and prose removals are mostly shared boilerplate (licence headers, import blocks, standard arXiv phrasing),
not a contamination finding. The filter is deliberately coarse.

Two consequences:
- Decontamination does **not** cover public benchmarks, because no downstream probe is measured (O-11).
- "math" here is competition-style worked solutions, and "prose" is arXiv text, which also contains math. The §4.3 math-vs-code breakdown is therefore NuminaMath vs codeparrot.

## O-5. Arm A's learned depth prior

The pre-registration gives "entropy-regularised learned depth prior (mean target R = 5, initialised from PLN-5, R_max = 32)".
The existing `LearnedDepthPrior` class in `btm_upcycle.py` is **not** this prior: it is a per-token gate that only adds a loss
term, and the loop still always runs `loop_steps` times. The harness instead implements Part II (arXiv:2610.06833) eq. 5–6,
Alg. 2 and App. B.3:
- an unconditional categorical over R ∈ {1..32}, initialised at the capped PLN-5 with σ = 0.5 and μ recalibrated so E[min(R, 32)] = 5;
- one depth sampled per micro-batch, and the model runs exactly that depth;
- REINFORCE on the logits with reward exp(−CE), an EMA baseline and a PopArt scale.

Values taken from the paper, which need confirmation:

| Setting | Value |
|---|---|
| λ_H | 0.01 |
| λ_m | 1 |
| EMA ν | 0.95 |
| prior Adam learning rate | 1e-3, betas (0.9, 0.999) |
| warmup with frozen logits | 32 updates |

R_max is 32 (pre-registration), not the paper's 64.

## O-6. Truncated BPTT detached the prelude (code change in this PR)

With `truncated_bptt_steps < loop_steps`, `LoopedExpertBackbone` detached the injected prelude output at the window start.
As a result, **the embeddings and the prelude block received no gradient at all**; this was measured on CPU. Part II
App. B.3 keeps gradients flowing to the prelude through the injection at each backpropagated pass.

The fix:
- This PR adds `truncated_bptt_detach_injection` to `LoopedExpertBackbone`.
- The default `True` keeps the old behaviour, which existing tests rely on.
- E7b-1 passes `False` for Arms A and B.
- A test covers both settings.

## O-7. Arm B: BPTT window and injection

- **BPTT window.** The pre-registration gives b = 3 for Arm A only, and calls B "identical" apart from depth and
  injection. The harness uses b = 3 for B too. The alternative is full BPTT, as in Part II's Fixed R = 5 baseline (more
  time for B). Still open for the owner.
- **Injection (Amendment 2 (b)).** §4.1 explicitly requires "additive injection" for B, so B does not use OrthoInj.
  - The default `arm_b_injection="part2_add"` is Part II's additive form (eq. 7 / Table 7 / eq. 24): `zeta = Λ h + q`.
  - It uses the same `Δ`, `α`, `W` parameters and initialisation as Arm A's OrthoInj, the same `h⁰ = 0`, and no prelude RMSNorm.
  - So A and B start from identical weights and differ only in the depth prior and the projection `Q_q`.
  - `"add"` (the E7b-0 `h + e` from step 2) remains available.

## O-8. OrthoInj formula (settled by Amendment 2 (a))

- **E7b-0 (`orthogonal_input_injection`)** computes `h + (u − proj_h u)`: it projects the *input* off the state. Part II
  App. E.2 (p. 46) calls projecting the other operand a different method. Kept as `orthoinj_variant="e7b0"`, unused.
- **Default `orthoinj_variant="part2_full"`** is Part II eq. 8 (p. 9) with Table 7 / App. B.4 (p. 26):
  - `zeta = Q_q Λ h + q` with `Q_q = I − q qᵀ/(‖q‖² + 1e-6)`, inner products in FP32;
  - `Λ = diag(exp(−Δ⊙α))`, `Δ = softplus(Δ_raw)`, `α = exp(α_raw)`, shared across visits;
  - `q = Δ ⊙ W e`, with `e` the prelude output without prelude RMSNorm and `W` a full, bias-free d × d matrix;
  - initialisation `W = I`, `α = 1`, `Δ = ½ log 5`.
- **Two choices not fixed by the cited text:**
  - `h⁰ = 0` (Part II uses a small random state, std d^−1/2). Zero keeps cached and uncached decoding deterministic, so G0 can be checked.
  - Injection at every recurrence r = 1..R.
- **G0 re-checked** on CPU in fp32 (`scripts/e7b1_gate_g0_part2.py`, `artifacts/experiments/E_E7B1_G0_PART2_2026-12-20.json`): MET for A (`part2_full`) and B (`part2_add`).
  - Full cache vs uncached: max |Δlogit| = 8.2e-7 for A and 7.2e-7 for B.
  - Terminal over full KV bytes at L = 2056: 0.333 (4 of 12 banks).
  - Off-by-one-position negative control: Δ = 9.1e-3 for A and 1.3e-2 for B, so it fails equivalence as required.

## O-9. Optimisation (same for every arm)

- AdamW: peak learning rate 1e-3, betas (0.9, 0.95), weight decay 0.1 (none on norms and biases), gradient clipping 1.0.
- Warmup-stable-decay schedule: 5 % linear warmup, 10 % cosine decay to 0.1 × peak.
- Sequence length 1,024; batch 8 × 4 accumulation = 32,768 tokens per step.
- No learning-rate sweep: Part II tunes the rate per run; this is not affordable here.
- fp16 autocast with fp32 master weights and `GradScaler`; no bf16 (T4).
- The seed changes initialisation and depth sampling only; data order is fixed.

## O-10. Evaluation protocol

- **Δ_KV_ppl** follows Part II App. D.4:
  - the first half of each 1,024-token test sequence is prefilled into a `LoopedKVCache` (`full` = 12 banks, `terminal` = 4 banks);
  - the second half is scored in one cached pass.
  - Prefilling everything would make full and terminal identical (an empty terminal cache equals the uncached forward), so Δ_KV would be 0 by construction.
- Arm C is scored on the same 512 continuation tokens, with its 4-bank full cache.
- There are 384 test sequences (128 per domain). Each sequence is one bootstrap unit: seeds are averaged per sequence, then 10,000 resamples.
- The validation split is never used for selection: the final checkpoint is scored, and there is no λ_H selection (the pre-registration mentions entropy-weight selection, but no sweep is budgeted).

## O-11. Downstream probes

The code and reasoning probes (≥ 128 prompts, McNemar) are **not measured**. At 120M parameters and ≤ 100M tokens they
would sit at floor. G1 is therefore applied without its "downstream accuracy drop ≤ 1.5 pts if measured" clause. The final
receipt says so.

## O-12. Memory and VRAM (G3)

- **Measurement:** an fp16 copy of each model prefills L − 1 tokens and decodes one, for L ∈ {1024, 2048, 4096}. The recorded value is `torch.cuda.memory_allocated()` with the cache alive minus before. The peak (`max_memory_allocated`) delta and `cache.nbytes()` are recorded too.
- **Compression for G3:** Arm A, worst seed, at L = 2048.
- **Free-VRAM side of G3:** the minimum free VRAM seen by the guard. The guard checks `torch.cuda.mem_get_info()` after every optimiser step and after every evaluation batch and memory measurement, and aborts below 4,300 MiB. It also caps the process with `set_per_process_memory_fraction` (free VRAM at start − 4,300 − 512 MiB for the CUDA context). The final receipt records the minimum free MiB seen, the free MiB at start and `max_memory_reserved`.
- CPU numbers (smoke) can never pass G3.

## O-13. Latency (G5)

- Setup: fp16 copy, prompt of 128 tokens, 2 warm-up tokens, then 64 decoded tokens one per call, at batch 1 and 4.
- The caveat is raised if A (terminal) is more than 2.5× slower than C at batch 1 **and** A's tokens/s at batch 4 is not above C's.

## O-14. Residual curve (H3)

- Computed on 32 test sequences, for t = 1..12, with h⁽⁰⁾ = prelude output.
- A and B are both run 12 loops, which is beyond B's trained depth of 5.
- The fraction of tokens with r ≤ 0.05 is reported at t = 5 and t = 8.
- With the Part II recipes the initial state is h⁰ = 0, so r⁽¹⁾ = 1 for every token by construction. The informative points are t ≥ 2.

## O-15. Gate arithmetic

- **G1:** the upper end of the 95 % CI of Δ_KV(A) − Δ_KV(B) must be < 0, **and** the point estimate of Δ_KV(A) on the seed average must be ≤ 2 %.
- **G2:** the upper end of the CI of log PPL_terminal(A) − log PPL(C) must be < 0.
- **G4:** per-seed point estimates of both differences must be negative for every seed.
- **G0:** re-checked for each (arm, seed) on the fresh fp32 model before training. If it fails, the harness stops, so no verdict is ever produced from a run without G0.

## O-16. fp16 failures

- A micro-batch with a non-finite loss is left out of the prior update.
- Skipped optimiser steps are counted: GradScaler reduces its scale on inf/NaN, and on CPU a non-finite loss skips the step.
- After 50 consecutive steps with a non-finite loss, the run saves a checkpoint and stops. Arm A can sample depths up to 32 in fp16, which is where overflow is most likely.

## O-17. Not implemented

- Arm D (Untied-12, optional).
- Downstream probes (O-11).

## Launch

The interpreter with CUDA torch on this VM is `/home/callensxavier_gmail_com/venv/bin/python`. It has torch
2.12.1+cu130 with sm_75 kernels and transformers 5.12.1, the same versions the CPU tests ran with. The driver is
580.196.07. The `agora_control/venvs/e7b` venv is CPU-only.

```bash
cd /home/callensxavier_gmail_com/HiveMind   # a checkout of this branch
# Check everything without the GPU (prints the plan, writes nothing):
PYTHONPATH=src /home/callensxavier_gmail_com/venv/bin/python scripts/e7b1_run.py run \
    --tokens-per-run 33300000 --owner-approved-over-budget --window-utc 07:00-16:30 --dry-run \
    --corpus /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e7b1/corpus \
    --out /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e7b1/runs
# GPU run (owner "go" only), between 07:00 and 16:30 UTC; the same command resumes after an abort:
PYTHONPATH=src /home/callensxavier_gmail_com/venv/bin/python scripts/e7b1_run.py run \
    --tokens-per-run 33300000 --owner-approved-over-budget --window-utc 07:00-16:30 \
    --corpus /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e7b1/corpus \
    --out /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e7b1/runs

# CPU smoke (tiny model, a few steps; no verdict)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python scripts/e7b1_run.py smoke
```

**What `run` does:**
- refuses to start outside the window, or when the central estimate exceeds the hours left in it (override with `--allow-window-overrun`);
- holds the shared lease `/mnt/disks/disk-socrateai-local-1/gpu_lease/gpu_lease.py` (holder `hivemind-e7b1`) for the whole run, refreshing it at each arm and each hourly checkpoint;
- caps VRAM at free-at-start − 4,300 − 512 MiB. If another job still occupies the T4 at launch (6.8 GB were in use on 20 Dec), that cap may be too small for micro-batch 8;
- refuses any path under `/opt/hivemind/t4/`;
- resumes from `run_<arm>_seed<k>/ckpt.pt`, written hourly and at the hard stop with model, optimiser, scaler, prior and RNG state;
- writes `eval_<arm>_seed<k>.json`, per-seed `RECEIPT_E7B1_SEED<k>.json` and `RECEIPT_E7B1_FINAL.json` (content SHA-256 + `.sha256` sidecar). The final receipt carries the verdict `MET` / `NOT_MET` / `INCONCLUSIVE` plus the G5 flag. After a hard stop it writes `RECEIPT_E7B1_ABORTED_<utc>.json` instead, with no verdict, and exits with code 3.
