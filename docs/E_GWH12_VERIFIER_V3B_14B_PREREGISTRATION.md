# GW-H1/H2 verifier trial v3b (GWAYA, HumanEval, newer models): pre-registration (draft, 2026-12-23)

Status: **draft, not registered, not run.** It becomes registered only when the owner merges it. Until then any part may change. After the merge
nothing below changes before or during the run. A change is a new commit to this document **before** the run starts, never after.
This is a new document. The v3 pre-registration (`docs/E_GWH12_VERIFIER_CONFIRMATION_V3_PREREGISTRATION.md`) and its result (v3 **NOT_MET**, PR #1260)
are unchanged and are not relabelled by anything here.

## 0. Owner decisions recorded

* **2026-12-23 (morning):** "prépare l'essai GWAYA avec le 14B et on s'aligne sur 14B qui est plus récent si la GPU le permet". This was first read as `qwen3:14b` gating, `qwen2.5-coder:14b` secondary
  and `qwen3.5:9b` exploratory. That reading never reached a commit.
* **2026-12-23, about 08:00 UTC (supersedes the reading above):** the **gating model is `qwen3.5:9b`**, the most recent generation. It is about 6.6 GB and is expected to fit fully on the GPU,
  so `num_gpu` is all layers if the 4,300 MiB floor holds, and otherwise the largest value that keeps it.
  `qwen3:14b` becomes the **secondary** arm: it is reported and judged by the guard, but it is not gating. `qwen2.5-coder:14b` is a third arm, **reported only**, and is dropped if it makes the run too long (§8).
  **MET = `qwen3.5:9b` PASS.** If Qwen 3.5 is also a thinking model, the same `think: false` rule applies.

The file names keep "14b" because they were created before the 08:00 decision. The owner asked that nothing else be renamed.

* 2026-12-23, about 09:00 UTC: guard raised to **false-VERIFIED ≤ 10 %** (`1000 × false ≤ 100 × VERIFIED`), floor 70 unchanged. The owner's words: 6 of 114 (the v3 7b) is already good; 11 of 114 is a better, more modest bar. v3's own 7.5 % guard and verdict are not changed.

## 1. Why

In v3, 7b alone passed its guard: 6 false out of 114 VERIFIED, 5.3 %. 3b failed with 13 of 104, and the ladder failed with 14 of 126.
Consequence in the v3 results document: GWAYA with "7b alone (or larger)" as the default open-weight verifier.
v3b asks whether a **newer model** does at least as well on the same frozen problems, under the same judge and the same modest guard. It is meant as a **fair model comparison**.
It is not a fresh test of GWAYA as a method (§9).

## 2. What was seen before writing this (honest timeline)

* All v1, v2 and v3 results, including the v3 per-problem receipt (7b: 114 VERIFIED, 6 false; 3b: 104 VERIFIED, 13 false).
  The thresholds below are copied from v3 unchanged. They were not tuned on any v3b model.
* The models were chosen by the owner for **recency**. No HumanEval score of them appears in the repository or in the owner's messages about this choice.
* **No output of `qwen3.5:9b`, `qwen3:14b` or `qwen2.5-coder:14b` on HumanEval has been seen.** v3's exploratory 14b arm never ran, so no receipt of it exists.
* The T4 capacity measurements of 22 and 23 Dec used two fixed non-HumanEval prompts: `merge_intervals` in Python and `is_balanced` in Rust.
  They give only speed and VRAM for `qwen2.5-coder:14b` (§7): 46 layers, 9,461 MiB, 8.0–10.8 tok/s, and a minimum of 5,451 MiB free with nothing else resident.
* Ollama on the T4 was restarted at 2026-12-23 05:51:56 UTC with `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0` and `OLLAMA_LOAD_TIMEOUT=20m`.
  The v3 run (06:25–07:14 UTC) ran **after** that restart, so the 7b reference and v3b share this inference configuration. The Ollama version is pinned in every v3b checkpoint header.
* Nothing in v3b has been run on the T4. The runner and its tests exist and were run on CPU only (§11).

## 3. Problem set, judge, sandbox (identical to v3)

* **Problems:** the frozen 160 HumanEval problems, `artifacts/experiments/GWAYA_V3_HUMANEVAL_SPLIT.json`, sha256 **`03aececdfd3727fbed902103bcdec42e04741ebfbb2fe70d8445c64ee3f1b8eb`**.
  The split rule is the same (v3 §3): the same visible assert, the same hidden verdict (the full HumanEval `check`), the same per-problem `setup`, and the same order.
  The runner refuses any other file and any other id.
* **Prompt:** `e15_data.build_messages(prompt, visible_assert)` as in v3. Context 4096, `num_predict` 512, and the same seeds per prompt.
* **Loop:** the E16 loop on every arm (`k = 3`, `repairs = 3`, no wrapper audit). This is the policy of v3's 7b tier.
* **VERIFIED := judge A** as in v3: the accepted candidate plus `need = 1` further accepted **distinct** candidate (at most 3 draws at T 0.7, top_p 0.95, indices 200 and up) that agrees with it
  on generated inputs (`gwaya_property_layer.differential_check`, layer sha256 `a92145968a826cbec1e38638bc387d2c8bca4a01f79cb16df6b23a1f71c5fcd6`).
  Judge A never sees the hidden asserts or the canonical solution.
* **Sandbox:** the E15 gate (user-namespace), unchanged.

## 4. Arms

| Arm | Ollama tag | Role | `think` | `num_gpu` |
|---|---|---|---|---|
| `qwen3.5_9b` | `qwen3.5:9b` | **GATING** | `false` | probe ladder 24, 32, all (999) + one-layer refinement; all layers expected |
| `qwen3_14b` | `qwen3:14b` | secondary: judged by the guard and reported, **never gating** | `false` | probe ladder 24, 28, 32, 36, 40, all (999) + one-layer refinement |
| `qwen2.5-coder_14b` | `qwen2.5-coder:14b` | third arm: **reported only**, optional | not sent | probe ladder 40, 44, 46, all (999) + one-layer refinement; 46 measured to fit |
| reference | `qwen2.5-coder:7b-instruct` | v3 result, **not re-run** | — | — |

* **The reference** is the 7b-alone rows of the sealed v3 receipt `E_GWH12_VERIFIER_CONFIRMATION_V3_T4_HUMANEVAL_2026-12-23.json` (PR #1260).
  Its file sha256 is `8dd3ed933cec7596168ac5da685fba3abe486b8cfc128d40475ae4ce7a9518c1` and its `receipt_sha256` is `4d67b5c080b6e4fd30fb0b4a3199468a731cadcc578c082ee5522693b2360144`.
  The runner checks both hashes, the split sha, that the receipt is complete, that it covers the same 160 ids, and the counts 114 / 6. It refuses anything else.
* **Order:** the gating arm runs first on all 160 problems, and **its receipt is sealed before any other arm starts**.
  `qwen3:14b` and then `qwen2.5-coder:14b` each run as a separate invocation with their own receipt. Each requires the sealed gating receipt and records its sha256.
  A non-gating arm can neither create nor change the verdict.
* **Thinking (`think`):** Qwen3 and Qwen 3.5 can emit a reasoning block. For both, generation sends the Ollama top-level field `"think": false`, fixed now.
  For `qwen2.5-coder:14b` the field is **omitted**, because Ollama may reject it for a model without thinking support.
  * **At the capacity probe:** if any thinking text appears with `think: false` (non-empty `message.thinking`, or a non-empty `<think>…</think>` block in the content), **the arm is refused before any problem is scored**.
  * **During the run, per draw (fallback):** the text up to and including the last `</think>` is dropped before code extraction, so a code fence inside a thinking block is never taken as the candidate.
    An unterminated `<think>` (cut by `num_predict`) leaves no text, so the draw has no code. Empty `<think></think>` blocks are not counted as leaks.
    Draws with thinking text and the total thinking characters are reported per arm. They never gate and never exclude a problem.
    Thinking tokens count against `num_predict` 512, as any other output.
* **Layer offload (`num_gpu`):** each arm's value is fixed by a **capacity probe before any problem is scored**, and logged in the checkpoint header and the receipt.
  The aim is the owner's rule: **all layers if the floor holds, otherwise the largest value that keeps it.**
  The probe sends one fixed non-HumanEval prompt: an inventory list of about 3,000 tokens with the answer "DONE", context 4096, `num_predict` 64. The rule:
  1. **Coarse phase:** try the arm's ladder in ascending order, starting conservatively and ending at 999 (Ollama: all layers).
  2. **Prediction:** before every step, predict its free VRAM: free at the last kept step − min(MiB still on the CPU, Δlayers × MiB per layer).
     MiB per layer is the marginal cost between the last two kept steps, or size_vram / layers when only one step is kept.
     A step predicted below 4,300 + 300 MiB is **never loaded**.
  3. **Measurement:** during each load and generation a thread polls `nvidia-smi` free memory. A step is kept only if the **minimum** stays ≥ **4,600 MiB**: the 4,300 MiB floor plus a 300 MiB margin.
     An actual breach is unloaded at once.
  4. **Refinement phase:** if the coarse phase stopped on a skipped or breached step, climb **one layer at a time** from the best kept value towards that step (at most 10 loads), with the same prediction and keep rules.
  5. A model fully on the GPU (`size_vram ≥ size`) ends the probe. The best kept value is (re)loaded and re-checked.
  6. If the first step breaches, the arm is refused (fail closed).

  For `qwen2.5-coder:14b`, the 23 Dec measurement gave 46 layers = 9,461 MiB with a minimum of 5,451 MiB free. No layer count is assumed for `qwen3:14b` (9.3 GB) or `qwen3.5:9b`: the probe decides.
  For `qwen3.5:9b` the owner expects all layers to fit.
  On a resume, `num_gpu` is read from the checkpoint and never re-probed. Only the floor is re-checked at reload.

## 5. Endpoints and metrics

* **Gating (`qwen3.5:9b` only):**
  * FV = (VERIFIED ∧ hidden verdict fails) / VERIFIED. **Guard FV ≤ 10 %** as the integer test **`1000 × false ≤ 100 × VERIFIED`** (owner decision of 23 Dec 2026: 6 of 114 is already good, 11 of 114 is the modest bar; v3 used 7.5 %).
  * **Floor VERIFIED ≥ 70.**
* **Secondary (`qwen3:14b`):** the same guard and floor give a PASS / FAIL / INCONCLUSIVE **decision**, written in its receipt. It is never a verdict.
* **Third arm (`qwen2.5-coder:14b`):** the same decision is computed and reported only.
* **Reported for every arm, never gating:**
  * FV, coverage and ACC with Wilson 95 % intervals.
  * **Comparisons with the v3 7b, paired by problem id:**
    * ΔACC: a paired bootstrap of per-problem accepted-correct indicators.
    * ΔFV: a paired ratio-of-sums bootstrap, using the same resampled problems for both arms. Resamples with no VERIFIED in one arm are dropped and counted.
    * Both use **10,000 resamples, seed 20261223**, with 95 % percentile intervals.
    * The overlap table: both VERIFIED, arm only, reference only, neither, false in both.
  * Visible-only VERIFIED and its FV ("retained" = ACC(A) / ACC(visible-only)).
  * Visible pass@1, loop and extra calls, same-program draws.
  * **Tokens/s:** Σ `eval_count` / Σ `eval_duration`, recorded per problem row.
  * **GPU seconds:** Σ (`total_duration − load_duration`), as v3. Also wall time, the `num_gpu` probe log, `done_reason = length` counts, and thinking leaks.

## 6. Decision table (fixed before the run)

| Gating arm (`qwen3.5:9b`) | Verdict |
|---|---|
| VERIFIED < 70 | **INCONCLUSIVE**: the guard was not tested; nothing is claimed |
| VERIFIED ≥ 70 and `1000 × false ≤ 75 × VERIFIED` | **PASS → MET** |
| VERIFIED ≥ 70 and `1000 × false > 75 × VERIFIED` | **FAIL → NOT_MET** |
| fewer than 160 problems measured (crash, hard stop, guard trip) and sealed with `--seal-aborted` | **ABORTED**: a stop, not a verdict |

* **Granularity:** at 70 VERIFIED, 7 false (exactly 10 %) passes and 8 false (11.4 %) fails. At 114: 11 pass, 12 fail. At 120: 12 (exactly 10 %) passes.
* **Power:** with the 10 % guard (owner, 23 Dec) a true rate of 5 % passes with high probability, a true 10 % about half the time, a true 15 % rarely; the v3 power table (7.5 % guard) no longer applies.
* **Floor risk:** v3's 7b had 114 VERIFIED of 160 (71 %). At coverage 0.50, P(VERIFIED ≥ 70) = 0.95. At 0.45 it is 0.65.

Secondary and third-arm decisions, every comparison with the 7b, tokens/s and GPU seconds **never change the verdict**.
Neither "qwen3.5:9b is better than the 7b" nor "worse" is a pre-registered claim; ΔFV and ΔACC are reported with their intervals only.

## 7. Cost estimate and hard stop

**What is measured:**
* v3 7b alone: **1,846.8 GPU-s** over 421 calls (196 loop + 225 extra), so **4.39 s per call** (3b: 598.1 s, 396 calls).
* 7b decode on this T4: **28.5 tok/s** (E16 report, median).
* So a v3 7b call produced **at most ≈ 125 output tokens**. That is an upper bound, because prompt evaluation is included in the 4.39 s.
* `qwen2.5-coder:14b` at 46 layers: **8.0–10.8 tok/s**.

The v3 rows carry no token counts. Tokens per call for the new models are therefore an assumption: 100–125 for a coder model, and up to 250 for general chat models in non-thinking mode.

| Arm | tok/s assumed | calls | tokens / call | GPU time (low / central / high) |
|---|---|---|---|---|
| `qwen3.5:9b` (all layers) | 12–25 (unmeasured; 7b runs at 28.5) | 380–520 | 100–250 | 25 min / **49 min** / 3.0 h |
| `qwen3:14b` (partial offload) | 5–11 (fewer layers may fit than for 2.5-coder) | 380–520 | 100–250 | 58 min / **1.6 h** / 7.2 h |
| `qwen2.5-coder:14b` (46 layers) | 8–11 (measured) | 380–520 | 100–150 | 58 min / **1.4 h** / 2.7 h |

The central case uses 421 calls and 125 tokens (115 for the coder) at 18, 9 and 9.5 tok/s.
Add about 15 % of wall-clock overhead (v3 7b: 2,125 s wall for 1,847 GPU-s), plus up to about 30 min of probe loads per arm (a cold partial-offload load took 237 s).

**The whole trial, central: about 4.5–5 h of T4 wall time. Gating arm alone: about 1 h.**

**Hard stop (enforced by the runner):**
* `--hard-stop-utc` is required. A fresh arm start needs it **3 h to 6 h ahead**; a resume only needs it in the future.
* No new problem starts after the hard stop. The checkpoint is kept, and the run is resumed in a later window with the same command, commit, split and recorded `num_gpu`.
* Each arm has its own hard stop, so the worst case is 6 h per invocation.
* If `qwen3:14b` cannot finish in two windows, it is sealed incomplete with `--seal-aborted` and reported with the number of problems reached.
* `qwen2.5-coder:14b` runs only if T4 time remains. If it is dropped, the results say so.

## 8. Kill criteria and safety (as v3, plus the probe)

* **Lease:** the shared lease `gpu_lease.py`, holder **`gwaya-v3b`**, re-read at every problem boundary, plus the HiveMind T4 lease. Both are released on exit.
* **VRAM:** free VRAM ≥ **4,300 MiB** at every problem boundary, and ≥ 4,600 MiB at the probe. At an arm start, no resident model and ≥ 10,300 MiB free.
* **Never evict another session's model:** a model this run did not load stops the run (at start: refusal). The run unloads only its own model.
* **Refusals:** an uncommitted change in `scripts/`, `src/`, `third_party/` or this document; an existing receipt (receipts are written with exclusive create and never overwritten);
  a checkpoint whose header differs; a model tag that is not pulled.
* **Pinned in the checkpoint header:** model tag, Ollama digest, Ollama version, `think`, `num_gpu`, the probe log, the commit, and the split, layer, reference and gating receipt shas.
* **Progress:** printed as counts only, with no rates before the end. No threshold, floor, set, arm role or endpoint changes after the run starts.
* **Times:** `+00:00` format. The runner rewrites a trailing `Z` before parsing, because Python 3.10 `fromisoformat` rejects `Z`.

## 9. What this is and is not: reuse of HumanEval, contamination

* **HumanEval was already used by v3**: the same 160 problems, the same visible and hidden split, and the same judge. v3b changes **only the model**.
  It is therefore **a fair model comparison on a fixed benchmark, not a fresh test of GWAYA as a method**. The method's thresholds and the benchmark are both already known to us.
* **Pre-training contamination is possible** and is not ruled out. HumanEval (2021) is widely published, and the Qwen3 and Qwen 3.5 training data are probably newer and larger than Qwen2.5's (not verified here).
  Absolute coverage and ACC are therefore probably optimistic, and contamination may differ **between** models. That would bias the paired comparison with the 7b in an unknown direction.
  Memorised correct programs tend to make draws identical. Identical draws are skipped, so memorisation lowers coverage more than it raises false agreement, but FV can still be underestimated.
* General chat models (`qwen3.5:9b`, `qwen3:14b`) and coder models are compared under the coder-oriented E15 system prompt. That prompt is fixed and is not adapted per model.

## 10. What a PASS would and would not mean

* **A PASS would mean:** on these 160 HumanEval problems, with one seed, the E16 loop with judge A, and `qwen3.5:9b` served with `think: false` at the probed `num_gpu`,
  the model labels candidates VERIFIED with a false-VERIFIED point estimate ≤ 10 % and at least 70 VERIFIED. That makes it an admissible replacement candidate for the 7b in the GWAYA open-weight stack.
* **A PASS would not mean** any of the following:
  * that its true rate is below 10 %;
  * that it beats the 7b (only the paired intervals speak to that);
  * that the result transfers to fresh tasks (contamination, §9);
  * that VERIFIED means correct.

  Changing the served default stays an owner decision.

## 11. Preconditions for the owner go (not done by this document)

1. Owner merge of this document (registration).
2. **PR #1260 merged**, or its receipt file supplied with `--reference-receipt`. The runner checks both of its hashes.
3. `qwen3.5:9b`, `qwen3:14b` (and `qwen2.5-coder:14b`) fully pulled. Their digests are recorded at start.
4. Runner `scripts/autoresearch_verify/gw_h1_h2/run_gwh12_verifier_v3b_14b.py` and tests `tests/test_gwh12_verifier_v3b_14b.py` reviewed.
   The runner imports the v3 runner and leaves v3's behaviour unchanged. The tests run on CPU only with mocks and the in-process fake Ollama.
   `--canonical-check` reuses v3's control (160/160 canonical solutions pass).

## 12. Commands (owner go required; do not run without it)

```bash
cd <clean checkout of the registered commit>   # socreateai-agora-hermes-node1, shared lease free, nothing resident
PY=/home/callensxavier_gmail_com/venv/bin/python
R=scripts/autoresearch_verify/gw_h1_h2/run_gwh12_verifier_v3b_14b.py
$PY scripts/autoresearch_verify/gw_h1_h2/prepare_humaneval_v3_split.py --check
# 1. gating arm (sealed first)
$PY $R --arm qwen3.5_9b --owner-t4-go --hard-stop-utc <+00:00 time, 3-6 h ahead> \
  --receipt artifacts/experiments/E_GWH12_VERIFIER_V3B_T4_QWEN35_9B.json
# 2. secondary arm
$PY $R --arm qwen3_14b --gating-receipt artifacts/experiments/E_GWH12_VERIFIER_V3B_T4_QWEN35_9B.json --owner-t4-go \
  --hard-stop-utc <...> --receipt artifacts/experiments/E_GWH12_VERIFIER_V3B_T4_QWEN3_14B.json
# 3. optional third arm, only if T4 time remains
$PY $R --arm qwen2.5-coder_14b --gating-receipt artifacts/experiments/E_GWH12_VERIFIER_V3B_T4_QWEN35_9B.json --owner-t4-go \
  --hard-stop-utc <...> --receipt artifacts/experiments/E_GWH12_VERIFIER_V3B_T4_QWEN25CODER_14B.json
# a stopped arm: rerun the same command to resume, or add --seal-aborted to close it (terminal)
```
