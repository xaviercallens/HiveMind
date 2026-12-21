# E7b-2: does the learned depth prior win at the planned scale? (pre-registration, written 21 Dec 2026, before any code and any run)

Status: **PROPOSED, NOT RUN, NOT APPROVED.** Nothing here has run on GPU. Every threshold, seed count and design choice below is a
**proposal for the owner**; the owner's "go" (and any change to a proposal) must be recorded as an amendment at the end of this file
before the first run. This is a new document: it does not edit `docs/E7B_LOOPED_BACKBONE_TERMINAL_KV_PREREGISTRATION.md`
(with Amendments 1-2), which stays as written, and it does not change the E7b-1 verdict (NOT_MET, receipt
`artifacts/experiments/E_E7B1_FINAL_RECEIPT_2026-12-21.json`, summary `docs/E7B1_AND_GWAYA_V2_RESULTS_2026-12-21.md`).

The owner asked (« tester si l'avantage du prior apparaît à l'échelle prévue ») whether the advantage of the learned prior shows up at the
planned scale. E7b-1 ran 120M parameters on 33.3M tokens per run; the original pre-registration asks for >= 100M tokens per arm (§4.2).
E7b-2 is that 100M-token test.

## 1. What E7b-1 measured (the facts this design rests on)

| Fact (E7b-1, 120M, 33,292,288 tokens = 1,016 steps of 32,768 tokens, 384 test sequences) | Value |
|---|---|
| Terminal KV bytes at context 2,048, full -> terminal | 100.7 MB -> 33.6 MB, **3.0x**, for A and B alike |
| Terminal-KV perplexity cost (Δ_KV) | A +2.3e-5, B -1.3e-5: ~0 for **both**; so G1 cannot discriminate A from B |
| A vs C (untied-4), log-PPL(A terminal) - log-PPL(C) | +0.071 [0.067, 0.075]; A worse in all 3 seeds |
| Per-seed log-PPL(A terminal) - log-PPL(B terminal), derived from the receipt's `per_seed` | seed 1 -0.060, seed 2 +0.054, seed 3 -0.057 (mean -0.021, sd 0.065) |
| Speed on the T4 | 3.3 s/step for A and B (57 min per run); C 30 min per run (1.77 s/step) |
| A latency vs C | 2.5x slower at batch 1 |

The last-but-three row is the crux: the A-minus-B difference is **±5-6 % in perplexity with a sign that changes across seeds**. The
sequence-level bootstrap CI is narrow (it only measures test-sample noise); the seed-to-seed spread of the trained models is what
decides whether a difference between A and B is real. E7b-2 is designed around that spread, not around the sequence CI.

## 2. Question and hypotheses (each can fail)

**Question.** At 100M training tokens per run (the pre-registered budget), is the terminal-KV test perplexity of the learned-prior arm A
lower than that of the fixed-depth arm B by a margin, in every seed?

Notation: `d_s = mean over the 384 test sequences of [nll_A,s(terminal KV) - nll_B,s(terminal KV)]` for seed `s` (log-perplexity
difference; negative means A is better). `δ` is the margin (proposal: **δ = 0.02**, i.e. about 2 % in perplexity).

- **H-P (primary, decides the verdict).** `d_s <= -δ` for every seed `s`, with the paired bootstrap 95 % CI of `d_s` (10,000
  resamples over the 384 test sequences) entirely below 0, and the same holds for the seed-mean `d̄`. It fails if any seed has
  `d_s > -δ`, or a CI that includes 0.
- **H-S (secondary, reported, does not decide the verdict).** log-PPL(A, terminal KV) < log-PPL(C, full cache) in every A seed,
  against the C run(s), with CI below 0. E7b-1 failed this (+0.071). It fails if A is not lower than C in every seed.
- **G1-style KV degradation (reported only).** `Δ_KV(arm) = (PPL_terminal - PPL_full) / PPL_full` for A and B, each with a bootstrap
  CI. E7b-1 showed ~0 for both, so it cannot decide anything; it is reported for completeness and as a sanity check that terminal KV
  still costs nothing at 100M tokens. G3 (KV bytes >= 2.5x smaller at 2,048 context, measured, with >= 4,300 MiB VRAM free) is
  reported with the same measurement as E7b-1.
- **Reported, not decided:** latency (ms/token at batch 1 and 4), residual curves, by-domain breakdown (code / math / prose), exactly
  as in E7b-1.

## 3. Design

### 3.1 Arms, model, optimiser (unchanged from E7b-1)

- Arms A (learned prior + OrthoInj), B (fixed depth R = 5 + additive injection) and C (untied-4 baseline) exactly as in the E7b-1
  harness (`src/hivemind/core/e7b1_harness.py`, Amendment 2): OrthoInj is Part II eq. 8 in full (`zeta = Q_q Λ h + q`,
  `Q_q = I - q qᵀ/(‖q‖² + 1e-6)`, `Λ = diag(exp(-Δ ⊙ α))`, `q = Δ ⊙ W e`, `h⁰ = 0`, FP32 projection); Arm B uses Part II's additive
  eq. 7 (`zeta = Λ h + q`) with the same parametrisation. Nothing in the recipe, the optimiser (peak LR 1e-3, WSD schedule, weight
  decay 0.1, clip 1.0, b = 3 truncated BPTT), the entropy prior (σ = 0.5, λ_entropy 0.01) or the evaluation changes. There is **no
  tuning**: the only change is the token budget (and, if the owner picks it, the model size, §3.4).
- Amendment 1 holds: all arms trained and evaluated with `domain=None`.
- Model: 120M parameters (hidden 1,024, FFN 3,072, 16 heads, vocab 32,000, sequence length 1,024), as in E7b-1.
- Batch: micro-batch 4 x gradient accumulation 8 = 32,768 tokens per step (micro-batch 8 ran out of memory on the shared T4 in E7b-1;
  the config hash differs from the harness default for that reason, as in E7b-1).

### 3.2 Data: one epoch, same corpus for every arm

- Corpus: the E7b-1 corpus `/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e7b1/corpus` (`e7b1-code-math-prose-v1`; 50 % code,
  25 % math, 25 % prose; decontaminated 13-gram against val/test). Its `train.bin` has 100,009,477 tokens.
- "100M tokens per run" means **one pass over the corpus**: 3,051 steps x 32,768 = 99,975,168 tokens (99.97 % of the file; 34,309
  tokens unused). No token is seen twice within a run, which is the situation of Part II's pre-training. E7b-1's 33.3M runs
  consumed the first third of the same stream.
- The same fixed-order stream is read by **every arm and every seed** (the harness reads microbatch m of step s at a fixed offset).
  Consequence, stated as a limitation: seeds change initialisation (and the prior's sampling), **not the data order**, so the seed
  spread measured here understates the spread one would see with re-shuffled data.
- The 384 test sequences (128 per domain) are the same ones scored in E7b-1. They were scored but never used for selection or tuning,
  and nothing is tuned here, so reuse does not bias the comparison; they are however not fresh. A new test split would need a new
  corpus build (no spare data in the 100M file); the owner can ask for it (open choice O-4).
- Validation split: used only to monitor, never to select (no checkpoint selection, no early stopping, last checkpoint is scored).

### 3.3 Seeds and runs: the cheapest design that can answer the primary question

Measured step times (E7b-1, 120M, T4): A and B 3.3 s/step, C 1,016 steps in 30 min = 1.77 s/step. At 100M tokens (3,051 steps):

- A or B run: 3,051 x 3.3 s = 10,068 s = **2.80 h**.
- C run: 3,051 x 1.77 s = 5,406 s = **1.50 h** (the 30-minute E7b-1 run, tripled).
- Evaluation and profiling per run are not separately measured; the harness assumes ~5 % overhead (assumption, flagged). Totals are shown
  without and with it.

| Design | Runs | T4 hours, training only | With assumed 5 % eval overhead | Answers the primary question? |
|---|---|---|---|---|
| **D1 minimum** | A,B x seeds {1,2}; C x seed {1} | 4 x 2.80 + 1.50 = **12.7 h** | 13.3 h | Only a clear-cut result: 2 seeds can falsify H-P (one failing seed is enough), but cannot confirm it with the seed-consistency rule below used as a `MET` of 3 seeds. Verdict from D1 alone is capped at `NOT_MET` or `INCONCLUSIVE` |
| **D2 sequential (recommended)** | Stage 1 = D1; Stage 2 = A,B x seed {3}, run **only if** both stage-1 seeds satisfy `d_s <= -δ` | 12.7 h, extended by 5.6 h to **18.3 h** if stage 2 runs | 13.3 h / 19.2 h | Yes. Cheapest design that can reach `MET` (3 seeds, as in E7b-1) and that stops early, saving 5.6 h, when `MET` is already impossible |
| **D3 full** | A,B x seeds {1,2,3}; C x seeds {1,2,3} | 6 x 2.80 + 3 x 1.50 = **21.3 h** | 22.4 h | Yes, plus a seed-matched A-vs-C comparison (H-S with 3 C seeds) for 3.0 h more than D2's worst case |

Why not fewer than 2 A/B seeds: E7b-1's per-seed A-B differences (-0.060, +0.054, -0.057) show that one seed can show either sign; a
single-seed A-B comparison is not evidence. Why one C seed in D1/D2: H-S is secondary; C costs 1.5 h per seed against 2.8 h for A or B,
and E7b-1 already showed A worse than C in 3 of 3 seeds by +0.03 to +0.09, so one C run is enough to see whether that gap closes; a single C
run carries its own unmeasured seed noise, which H-S reports as a caveat.

**Run order for D2** (so that stage-1 decisions arrive early): A1, B1, A2, B2, C1, then (if allowed) A3, B3. All runs use the same
`train.bin`. Each run is 2.80 h, so one run fits in the 07:00-16:30 UTC window; see §6 on resume.

### 3.4 Larger model (350M) vs 120M: cost from measured throughput

§4.1 of the original pre-registration allows 120M-350M. 350M parameters here means hidden 2,048, FFN 6,144, 32 heads (the harness
builds 349-353M parameters for this shape; embedding and head 131M). The estimate scales the measured step times by the harness's
analytic FLOPs per token (A/B: 1.042 -> 3.656 GFLOP, x3.51; C: 0.549 -> 1.752 GFLOP, x3.19). The measured 120M times correspond to about
**10.3 TFLOPS achieved** for both A/B and C, so the same achieved rate is assumed at 350M (assumption: larger matmuls may reach a somewhat
higher rate; it is not measured).

| Model | A/B step | A/B run, 100M tokens | C step | C run | D1 (4 A/B + 1 C) | D2 worst (6 A/B + 1 C) |
|---|---|---|---|---|---|---|
| 120M (measured) | 3.30 s | **2.80 h** | 1.77 s | **1.50 h** | **12.7 h** | **18.3 h** |
| 350M (scaled, not measured) | ~11.6 s | ~**9.8 h** | ~5.65 s | ~**4.8 h** | ~**44 h** | ~**64 h** |

350M costs about 3.5x as much as 120M for the same token count. In addition, memory is **not** checked: at 120M a micro-batch of 8
already ran out of memory under the T4 headroom rule (>= 4,300 MiB free), and 350M parameters need roughly 2.9x the weight and optimiser
state, so a smaller micro-batch (<= 2) and a real memory test would be needed before any run. A single 350M A/B run (9.8 h) also
exceeds one 07:00-16:30 window. Because the E7b-1 gap is a seed spread of ±5-6 %, the scarce resource is **number of seeds**, not
model size: D1 at 120M (12.7 h) buys the same 2-seed information as ~44 h at 350M. **Proposal: 120M for E7b-2.** A 350M follow-up would be a
separate pre-registration, only worth its ~44 h if E7b-2 at 120M returns `MET` or a consistent, sub-margin advantage.

## 4. Statistics (fixed before any run)

- Per-sequence terminal-KV NLL arrays come from the harness evaluation receipts (`eval_<arm>_seed<s>.json`, key `nll`), 384 sequences
  per run, same sequences in every run.
- Per seed: `d_s` and its 95 % percentile CI by paired bootstrap over sequences (10,000 resamples, fixed resampling seed). Seed-mean `d̄`
  and its CI: bootstrap over sequences of the seed-averaged per-sequence differences.
- Seed spread: sd of `{d_s}` is reported. With three seeds a seed-level t-interval is too wide to be useful (t = 4.30 at 2 d.f.); the
  design instead requires **all** seeds to pass, which is the pre-registered G4 logic (sign disagreement downgrades to INCONCLUSIVE).
- Power, stated honestly (using E7b-1's sd = 0.065 as the seed spread and a normal approximation): if the true A-B difference were
  -0.05, the chance that a given seed shows `d_s <= -0.02` is 0.68, so all 3 seeds ≈ 0.31 and both of 2 seeds ≈ 0.46; for a true
  -0.13 (about 12 % in perplexity) the chance per seed is 0.95 and for 3 seeds 0.87. **E7b-2 can reliably confirm only a large advantage;
  a small one will most likely come out `INCONCLUSIVE`.** More seeds are the only remedy (open choice O-2).

## 5. Verdicts and kill criteria (proposed; the owner may change them before the "go")

Primary verdict (all `d_s` computed with the final-step checkpoint of each run; no selection among runs):

- **MET** = every run finished with G0 passing, three seeds of A and B finished, and for all three seeds `d_s <= -δ` with the CI of `d_s`
  below 0, and the seed-mean CI below 0.
- **NOT_MET** = no seed has `d_s <= -δ` with the CI below 0 (A is not better than B by the margin in any seed), including the case
  where A is worse in every seed.
- **INCONCLUSIVE** = anything else: seeds disagree (some satisfy, some do not), or fewer than the required seeds finished for a
  non-early-stop reason.

Secondary (H-S) and the KV/latency/memory items are reported next to the verdict and never change it. If the primary is `MET`
and H-S fails (A not better than C), the summary says so in the first paragraph: the learned prior would then beat fixed depth but still
not beat a non-looped model of equal memory, as in E7b-1.

Kill criteria (stop and report; no post-hoc rescue, no extra hyperparameter search):

- **K1 (early stop after stage 1, saves 5.6 h).** If after seeds 1 and 2 any `d_s > -δ` (or its CI does not exclude 0), `MET` is
  impossible: stop. If neither seed satisfies it, the verdict is `NOT_MET (early stop, 2 seeds)`; if exactly one does, `INCONCLUSIVE (early stop)`.
  The seed-3 pair runs only if both stage-1 seeds satisfy `d_s <= -δ`. (The owner may prefer to always run seed 3 for symmetry with E7b-1:
  open choice O-3, +5.6 h.)
- **K2 (numerical).** A run whose loss is non-finite for 50 consecutive steps (the harness's existing guard) is aborted. It is not rerun
  with another seed; it counts as a failed seed for that arm (verdict at best `INCONCLUSIVE`), and the failure is reported.
- **K3 (G0 or memory).** G0 preflight failure for any run, or free VRAM below 4,300 MiB at any sampled point (the existing guard), stops
  the experiment.
- **K4 (budget).** If the cumulative wall-clock exceeds 1.25 x the D-design estimate (D1: 15.9 h; D2 worst: 22.9 h) the experiment stops and the
  partial results are reported as aborted, not as a verdict. The owner decides about continuing.
- **K5 (window).** Runs start only inside the owner's window (07:00-16:30 UTC); a hard stop writes an `ABORTED` receipt (not a verdict).
  See §6 on resume.

## 6. Resource governance and known limitations

- **GPU:** only after the owner's explicit "go", under the shared T4 lease and the >= 4,300 MiB free-VRAM guard (`AGENTS.md` §1);
  `/opt/hivemind/t4/` is never touched. This document and its harness changes use only the CPU; they use no GPU.
- **Resume bug.** Resuming from a CUDA checkpoint currently fails (the RNG-state ByteTensor bug seen when C seed 3 had to be redone from
  scratch in E7b-1). It is being fixed in another pull request (`feat/x3-g0pp-and-e7b-resume-fix`) and is **not** fixed here. Until
  that fix is merged, an interrupted A/B run loses its progress (up to 2.8 h): start each run only with >= 3.0 h left in the window, or
  wait for the fix.
- **Output directory:** a fresh one (proposal `/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e7b2/runs`); E7b-1's receipts are
  never overwritten (the harness already refuses existing completed receipts of another config).
- **Limitations declared in advance:** (1) 120M parameters, still far below Part II's 1.6B and Part I's 8B/32B; (2) one corpus, one data
  order for all seeds (§3.2); (3) 2-3 seeds, so the power in §4 is low for small effects; (4) the test sequences are re-used from
  E7b-1; (5) downstream probes are not measured (as in E7b-1); (6) the C comparison rests on one seed in D1/D2; (7) the T4 times are
  the E7b-1 measurements, and may move with other jobs sharing the GPU.
- **Relation to E7b.** E7b-1's verdict (NOT_MET) is not edited. If E7b-2 is `MET`, whether it re-opens the E7b gate and the
  downstream interlocks (`GWAYA #20`, `JEPA-X⁴`) is a separate owner decision, taken in a new document; E7b-2 on its own does not change
  any other experiment's status.

## 7. Open choices for the owner (every default below is a proposal)

| # | Choice | Proposal | Alternatives (cost) |
|---|---|---|---|
| O-1 | Model size | 120M | 350M: ~44 h for D1, memory untested |
| O-2 | Design and seeds | D2 (stage 1 = A,B x 2 seeds + C x 1 = 12.7 h; stage 2 = seed 3 for A,B, +5.6 h) | D1 only (12.7 h, cannot reach `MET`); D3 (21.3 h, 3 C seeds); more seeds raise power at +2.8 h per A or B run |
| O-3 | Early stop K1 | on | always run seed 3 (+5.6 h) |
| O-4 | Test split | re-use the 384 E7b-1 test sequences | fresh test split: new corpus build, new decontamination |
| O-5 | Margin δ | 0.02 log-PPL (~2 % PPL) | 0.05 (~5 %: closer to E7b-1's noise, fewer false positives, lower power) |
| O-6 | Start | after the resume-fix PR is merged | start now with the window rule in §6 |
| O-7 | Eval overhead | assume 5 % (as the harness) | measure on the first run and re-plan |

## 8. Harness changes (minimal, CPU-only; tests in `tests/test_e7b2_plan.py`)

`scripts/e7b1_run.py` already had `--arms`, `--seeds`, `--tokens-per-run` and `--out` on `run`. Added: `--model-size {120m,350m}`,
`--micro-batch`, `--grad-accum` (tokens per step must stay 32,768) on `plan` and `run`; `--arms`/`--seeds` on `plan`, which now prints
`measured_plan` (hours from the E7b-1 step times, via `src/hivemind/core/e7b2_plan.py`); the `run` over-budget check now uses the
selected arms and seeds instead of always 3 x 3; a `analyze-e7b2` command (primary statistic and verdict from finished eval receipts);
and one import in `plan_report` (a lazy `transformers` import failed inside the meta-device context). A run with a subset of arms
writes per-seed receipts but no `RECEIPT_E7B1_FINAL.json` (existing behaviour). Nothing else in the harness changed; the resume bug is
not touched.

```
# hours (CPU)
PYTHONPATH=src python scripts/e7b1_run.py plan --tokens-per-run 100000000 --arms A,B --seeds 1,2 --micro-batch 4 --grad-accum 8
# stage 1 (owner "go" only; fresh --out)
python scripts/e7b1_run.py run --tokens-per-run 100000000 --arms A,B --seeds 1,2 --micro-batch 4 --grad-accum 8 \
    --corpus /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e7b1/corpus --out /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e7b2/runs
python scripts/e7b1_run.py run ... --arms C --seeds 1
python scripts/e7b1_run.py analyze-e7b2 --runs <out>
```

## 9. Amendments

None.

### Amendment 1 (owner decisions, 2026-12-21)

The text above this heading is unchanged. SHA-256 of the whole file before this amendment: `01c021bb909a8b01d24c23f49ae079bb8ade1870d5d60f4610f2606de94e9d43`. No run has started; nothing has run on GPU.

Owner decisions (« oui accord » on the proposals, then the model size corrected to « 120M »):

- **Model:** the same 120M model as E7b-1 (existing `120m` profile: hidden 1,024, FFN 3,072, 16 heads, vocab 32,000, untied embeddings): 121,134,080 parameters for A and B (equal shapes), 120,083,456 for C. No 150M profile exists in the harness.
- **Design D2:** stage 1 = A,B x seeds {1,2} + C x seed {1}; seed 3 for A and B only if both stage-1 seeds satisfy `d_s <= -δ`; early stop (K1) **on**.
- **Margin:** δ = 0.02 log-PPL. **Test set:** the same 384 E7b-1 test sequences. **Tokens:** 100M per run, one epoch (3,051 steps of 32,768 tokens; micro-batch 4 x grad-accum 8). **OrthoInj:** unchanged (Amendment 2 of the E7b pre-registration).
- **Evaluation overhead (O-7):** measured on the first run; the 5 % figure above is an assumption until then.
- **Start:** only from a frozen checkout of the branch that fixes the CUDA RNG-resume bug (`feat/x3-g0pp-and-e7b-resume-fix`, not merged at this date); not before.
- **Hours** (from the measured E7b-1 120M step times, 3.3 s/step for A/B and 1.77 s/step for C): stage 1 **12.7 h** training, 13.3 h with the assumed 5 % overhead; with seed 3 **18.3 h** / 19.2 h. Kill criterion K4 limits: 15.9 h (stage 1) and 22.9 h (with seed 3).
