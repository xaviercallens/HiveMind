# GW-H1/H2 verifier confirmation v3 (GWAYA, HumanEval): pre-registration (draft, 2026-12-22)

Status: **draft, not registered, not run.** It becomes registered only when the owner merges it. Until then any part may change; after the merge, nothing below changes
before or during the run (a change is a new commit to this document **before** the run starts, never after).
New document. The v1 and v2 pre-registrations, their results (`docs/E7B1_AND_GWAYA_V2_RESULTS_2026-12-21.md`: v2 **INCONCLUSIVE**), Stage A and `program.md`
are unchanged and are not relabelled by anything here.
Sources: `docs/PROPOSITIONS_TAILLE_ET_SUITE_2026-12-22.md` §1–3 and §8, `docs/BILAN_CONNAISSANCES_2026-12-22.md` §4, `LL.md` LL-2026-12c (§2 modest thresholds, §4 floor computed beforehand).

## 1. Why, and what changes from v2

v2 (241 fresh MBPP problems, judge A = differential testing) was INCONCLUSIVE only because the 1.5b tier had 99 VERIFIED for a floor of 100; 3b (5.2 %) and 7b (4.2 %) passed
their false-VERIFIED guards, and the 3b → 7b ladder had 181/241 VERIFIED at 5.0 % false-VERIFIED. v3 asks the same question on a new benchmark, for the configurations the owner
wants to ship (an open-weight model doing development and simple tasks under GWAYA, with a frontier model as teacher above it):

| | v2 | v3 |
|---|---|---|
| Benchmark | MBPP `full/test` minus `sanitized/test` (241) | **OpenAI HumanEval** (160 of 164 after the split rule); MBPP has no unused problems left |
| Configurations that gate | tiers 1.5b, 3b, 7b | **3b alone, 7b alone, ladder 3b → 7b**; 1.5b dropped (it added +4 VERIFIED for +16 % GPU in v2) |
| False-VERIFIED guard | 7.5 % / 7.5 % / 5.5 % | **one guard: ≤ 7.5 % (point estimate) for every configuration** (owner, 22 Dec: 4–5 % is already good for open weights) |
| Non-regression guard | candidate visible pass@1 ≥ control − 1 point | **dropped** with the control arm (single-guard instruction); the system-level comparison ladder vs 7b alone is reported instead (§5) |
| VERIFIED floor | 100 per tier, not computed against the set size | **70 per configuration**, computed now from v2 rates (§6) |
| Exploratory | — | `qwen2.5-coder:14b` as a third rung, **never gating** (§4) |

## 2. What was seen before writing this (honest timeline)

* All v1/v2 per-tier results above. The per-tier policies kept below (3b: `k=3, repairs=1` with the wrapper audit; 7b: the E16 loop) were chosen **after** v1 and confirmed on v2;
  they are tuned to MBPP. HumanEval is what makes this a test.
* **HumanEval was already run through one of our models**: E15 (`artifacts/experiments/E15_gwaya_rft_report.json`) ran all 164 problems through Qwen2.5-Coder-**1.5B**-Instruct
  (HF weights, conditions C0h/C2h, pass@1 about 67 %, descriptive only), and its gate control accepted the 164 canonical solutions (164/164). No receipt in the repository shows a
  **3b or 7b** run on HumanEval, and **no verifier, judge-A or false-VERIFIED result on HumanEval exists**. "Never seen" therefore holds for *this protocol and these tiers*,
  not for the benchmark: nothing in v1/v2/v3 was selected on HumanEval, but the benchmark is not virgin for the project (and see §9 on pre-training).
* While writing the split rule I read the **structure** of the 164 `check` functions (statement kinds, which asserts use which names) and checked on CPU that every canonical
  solution passes its own visible assert, its hidden asserts and the full test (160/160, no model involved). I did not look at any model output on HumanEval.
* No model has been run for v3. The v3 runner exists and is tested on CPU only (§11, note of 22 Dec); it has never run on the T4.

## 3. The problem set: frozen HumanEval visible/hidden split

HumanEval has no separate visible test (its prompts contain docstring examples; the tests live in `check(candidate)`). The following rule was fixed **before any model sees the v3 data**
and is implemented in `scripts/autoresearch_verify/gw_h1_h2/prepare_humaneval_v3_split.py` (tests: `tests/test_humaneval_v3_split.py`). The dataset code is parsed, never executed, by the script.

**Rule (exact).**
1. A **qualifying assert** is a statement *directly* in the body of `check` (not inside a `for` loop, an `if` or a helper) that is an `assert` whose test expression reads the name
   `candidate` and **no other free name except Python builtins** (names bound by a comprehension or lambda inside the expression do not count as free).
   So `assert True, "..."` lines, asserts on local variables (e.g. HumanEval/151 `assert candidate(lst) == odd_sum`), asserts on module helpers (HumanEval/33 `sort_third`),
   and asserts inside loops do not qualify.
2. **Visible assert** = the first qualifying assert in source order: its test expression only (the assert message is dropped), with every `candidate` NAME token renamed to the
   problem's `entry_point` (token-level, so string literals are untouched). It is a standalone statement like MBPP's `test_list[0]`, e.g. `assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True`.
3. **Hidden asserts** = the other qualifying asserts, renamed the same way. They are never shown to a model or to judge A (they are kept for reporting).
4. **Hidden verdict** (what "false-VERIFIED" is measured against) = the full original HumanEval `test` followed by `check(<entry_point>)`: the standard HumanEval judgement,
   identical to `scripts/e15_data.load_humaneval().all_tests`. It contains every assert, **including the visible one and the loop-based ones**, as MBPP's `all_tests` contained the visible test in v2.
5. **Exclusion**: a problem with fewer than 2 qualifying asserts is excluded (it would have no hidden qualifying assert) and listed.
6. **Setup** (executed before the candidate code, as in v2) = the prompt's top-level imports joined by newlines (exactly `e15_data.humaneval_setup`), followed by every other
   top-level statement of the prompt except the `def <entry_point>` itself. This differs from `humaneval_setup` on two problems only: HumanEval/10 (helper `is_palindrome`,
   which `make_palindrome` calls) and HumanEval/64 (an unused `FIX` string). Without it a correct candidate that returns only the entry function would fail HumanEval/10 for a
   missing helper; a candidate that redefines the helper overrides it. Stored per problem as `setup` in the frozen file.
7. **Order**: sort by numeric id, then `random.Random(20261223).shuffle`.

**Resulting counts (computed 2026-12-22 on this host from the local HF cache, `HF_HUB_OFFLINE=1`).**

| | value |
|---|---|
| Source | `openai/openai_humaneval`, snapshot `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`, `openai_humaneval/test-00000-of-00001.parquet`, sha256 `2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6` |
| Problems in source | 164 |
| **Included** | **160** |
| **Excluded** (qualifying asserts) | **4**: HumanEval/32 (0: random polynomial loop), HumanEval/34 (1), HumanEval/38 (0: random-string loop), HumanEval/50 (0: random-string loop) |
| Hidden qualifying asserts | 963 in total; per problem min 1, median 6 |
| Retained edge cases | HumanEval/33 (4 qualifying of 7 top-level asserts; the 3 using `sort_third` do not qualify), /44 and /53 (loop asserts ignored for the split, still in the hidden verdict), /129 (11 qualifying; one non-assert statement), /151 (6 of 7; the local-variable assert does not qualify) |
| Visible call repeats a docstring example (heuristic: the `entry_point(...)` call text appears in the prompt, whitespace ignored) | 92 / 160 |
| `sha256(json.dumps(ids))` (ids in run order, v2 convention) | `a3545e0cf0aed2ae4d018432bc70e3183230ba0a9c59701ad8662dba6c6bb8d9` |
| **Frozen file** `artifacts/experiments/GWAYA_V3_HUMANEVAL_SPLIT.json` (canonical JSON: sorted keys, `(",", ":")` separators, ASCII), sha256 | **`03aececdfd3727fbed902103bcdec42e04741ebfbb2fe70d8445c64ee3f1b8eb`** |
| CPU control (canonical solutions, no model; executed as `setup` + candidate + test in a separate `python -I` process, not in the e15 sandbox) | 160/160 pass the visible assert, the hidden asserts and the hidden verdict, both with candidate = prompt + canonical solution and with candidate = the entry-point `def` alone |

The v3 runner must refuse any problem file whose sha256 differs, and any problem id outside this file. The 92/160 overlap means the visible test often adds little beyond the
docstring: HumanEval's "visible" information is richer than MBPP's (the docstring examples) and this is a difference from v2, not a defect to correct.

## 4. Configurations and policy (frozen)

* **Models**: Ollama `qwen2.5-coder:3b` and `qwen2.5-coder:7b-instruct` (the 7b tier of Stage A, v1, v2); ctx 4096, `num_predict` 512, seeds per prompt exactly as v2 (`sha256(prompt|index)`), problem order as §3.
* **Prompt**: `e15_data.build_messages(prompt, visible_assert)`: the system prompt of E15, the HumanEval prompt (signature + docstring), then "Your code should pass this test:" and the visible assert.
  Setup = the frozen per-problem `setup` (§3 rule 6). The loop's acceptance uses the visible assert only (plus the wrapper audit where the policy uses it).
* **Per-tier policy (unchanged from v2)**: 3b `k=3, repairs=1` with the wrapper audit (committed `gwaya_escalation_policy.py`); 7b the E16 loop (`k=3, repairs=3`, no wrapper audit).
* **VERIFIED := judge A** on every tier, exactly as v2: the accepted candidate plus `need = 1` further accepted **distinct** candidate (`ast.dump` inequality; at most 3 draws at
  T 0.7, top_p 0.95, indices 200..) that agrees with it on generated inputs (`scripts/gwaya_property_layer.differential_check`, layer sha256
  `a92145968a826cbec1e38638bc387d2c8bca4a01f79cb16df6b23a1f71c5fcd6`). Not enough distinct accepted candidates: AUDITED. Inputs to A: candidate code, prompt, visible assert, setup; never the hidden asserts or the canonical solution.
* **Gating configurations** (all three are computed from the same per-tier rows, as `ladder_summary` does in v2):
  * **3b alone**: the 3b tier on all 160 problems.
  * **7b alone**: the 7b tier on all 160 problems.
  * **ladder 3b → 7b**: per problem, the 3b row if 3b is VERIFIED, else the 7b row. GPU seconds summed over the tiers a user would hit.
  Because the configurations share generations, **their verdicts are correlated**; they are not three independent tests.
* **Exploratory arm, never gating: `qwen2.5-coder:14b`** as a third rung (ladder 3b → 7b → 14b), E16 loop, `need = 1`, run **after** the gating receipt is written and sealed,
  only on the problems the ladder 3b → 7b did not VERIFY, in the §3 order. Partially offloaded: 40 layers on GPU, 9,458 MiB, 3.9–4.6 tokens/s measured
  (`artifacts/experiments/E_QWEN_T4_CAPACITY_2026-12-22.json`, minimum free 5,453 MiB **with nothing else resident**), so 3b and 7b are unloaded first. It has its own
  hard stop (at most 3 h); whatever it completes is reported in a separate receipt section labelled **exploratory**, with the number of problems reached. It can neither
  turn a verdict into MET nor into NOT_MET, and a crash or a stop of this arm does not touch the gating receipt.

## 5. Endpoints and metrics

* **Primary (gating), per configuration**: false-VERIFIED rate FV = (VERIFIED ∧ hidden verdict fails) / VERIFIED, point estimate, with the guard **FV ≤ 7.5 %**, and VERIFIED ≥ the floor (§6).
  The guard is evaluated in integers, never in floating point: **PASS iff `1000 × false ≤ 75 × VERIFIED`** (so 9 false of 120 = exactly 7.5 % passes).
* **Reported, never gating**, using the definitions of `docs/E_X4_GWAYA_E2E_PREREGISTRATION.md` §4:
  * **ACC** (accepted-correct rate) = (VERIFIED ∧ hidden verdict passes) / n, per configuration; **ΔACC = ACC(ladder 3b → 7b) − ACC(7b alone)** with a **paired bootstrap** 95 % interval
    (problems resampled, 10,000 resamples, seed 20261223). This is the system-level comparison: does climbing from 3b pay, at what GPU cost.
  * Wilson 95 % intervals for every rate (FV, coverage = VERIFIED / n, ACC).
  * Visible-only VERIFIED (Stage-A meaning) and its FV per configuration (v2 found A cuts FV by 2–3×); **retained** = ACC(A) / ACC(visible-only).
  * Visible pass@1 per tier; GPU seconds (Σ Ollama `total_duration − load_duration`) and wall time per configuration; counts of same-program draws and non-accepted draws.
  * Licence note for any release built on this (not part of the verdict): the 3B Qwen2.5-Coder licence may differ from the Apache-2.0 of 7B/14B; to be verified before publishing.

## 6. Floor and power, computed before the run

n = 160. Expected VERIFIED from v2 coverage (A): **3b 55.6 % → 89**, **7b 68.9 % → 110**, **ladder 3b → 7b 75.1 % → 120**.
The floor is set from the lowest gating configuration (3b): SD = √(160 × 0.556 × 0.444) = 6.3; 89 − 3 × 6.3 ≈ **70**. One floor for all three configurations: **VERIFIED ≥ 70**.

Probability of reaching the floor, P(VERIFIED ≥ 70) under Binomial(160, coverage):

| 3b coverage on HumanEval | 0.45 | 0.50 | 0.556 (v2) | 0.60 |
|---|---|---|---|---|
| P(≥ 70) | 0.65 | 0.95 | > 0.99 | > 0.99 |

(7b and the ladder are above 0.99 at their v2 coverage.) The floor is a risk only if HumanEval is much harder for 3b than MBPP was (coverage below 0.50).
**Granularity at the guard**: at 70 VERIFIED, 5 false (7.1 %) passes and 6 false (8.6 %) fails; at 89: 6 (6.7 %) passes, 7 fails; at 110: 8 passes; at 120: 9 (7.5 %) passes.

**Power of the guard** (probability that the point estimate is ≤ 7.5 %, given the true rate; Binomial):

| VERIFIED | true 4 % | true 4.5 % | true 5 % | true 7.5 % | true 10 % | true 12 % |
|---|---|---|---|---|---|---|
| 70 (at most 5 false) | 0.94 | 0.91 | 0.86 | 0.57 | 0.29 | 0.14 |
| 89 | 0.93 | 0.89 | 0.84 | 0.50 | 0.20 | 0.08 |
| 110 | 0.97 | 0.94 | 0.90 | 0.56 | 0.22 | 0.08 |
| 120 | 0.98 | 0.96 | 0.92 | 0.59 | 0.23 | 0.08 |

Plainly: a configuration whose true rate is at the v2 level (4–5 %) passes with probability 0.83–0.98; a true rate **at** the 7.5 % limit passes about half the time; a true 10 % rate
still passes about 1 time in 4 to 5. With three correlated configurations, P(all three pass) at true 5 % everywhere is between about 0.70 (independent: 0.84 × 0.90 × 0.92 at 89 / 110 / 120 VERIFIED) and 0.84 (fully correlated).
The guard can refute "well above 7.5 %"; it cannot confirm "below 7.5 %". The Wilson interval is reported next to every verdict.

## 7. Decision table (fixed before the run)

Per configuration (3b alone, 7b alone, ladder 3b → 7b):

| Condition | Decision |
|---|---|
| VERIFIED < 70 | **INCONCLUSIVE** (the guard was not tested; nothing is claimed about it) |
| VERIFIED ≥ 70 and `1000 × false ≤ 75 × VERIFIED` (FV ≤ 7.5 %) | **PASS** |
| VERIFIED ≥ 70 and `1000 × false > 75 × VERIFIED` | **FAIL** |

Overall:

| Verdict | Rule |
|---|---|
| **MET** | all three configurations PASS |
| **NOT_MET** | at least one configuration FAILs |
| **INCONCLUSIVE** | no FAIL, at least one configuration below the floor. The other configurations' results are reported as measured and promote nothing; the floor is not lowered and the set is not enlarged afterwards |
| **ABORTED** | the run stopped (crash, hard stop, guard trip) before all 160 problems of both tiers were measured. A crash is a stop, not a verdict; reported as aborted |

ACC, ΔACC, retained, visible-only numbers and the 14b arm never change these verdicts. MET on a subset of configurations promotes nothing.

## 8. Cost (estimate from v2 timings, not measured on HumanEval)

All three gating configurations need 3b **and** 7b on every problem (7b alone gates), so the cost is not the ladder's 2,841 s but 3b-all + 7b-all:
v2 1,159 s + 2,838 s = 3,997 GPU-s for 241 problems = 16.6 s per problem → × 160 = 2,654 s → × 1.23 (v2 overhead) ≈ **3,260 s ≈ 55 min of T4**.
HumanEval prompts and answers are longer than MBPP's (docstrings, `num_predict` 512 cap), so the planning range is **45–90 min**; the hard stop must leave at least 2 h.
**14b exploratory arm**: about 40 problems (the ~25 % the ladder does not verify), up to 6 loop calls + 3 extra draws of ~150–300 tokens at ~4 tokens/s, i.e. 300–450 s per problem:
**3–5 h**, capped at 3 h by its own hard stop. It runs only if T4 time remains; it is optional.
The T4 is not touched by this document, the split script or the tests.

## 9. Data hygiene and contamination

* HumanEval (2021) is one of the most widely published code benchmarks. **Qwen2.5-Coder may have seen it in pre-training** (problems, tests or solutions); this is possible and
  not ruled out here (I did not verify any decontamination claim of the model authors). Absolute pass@1, coverage and ACC are therefore likely optimistic.
* What contamination bounds: a model that memorised a solution tends to produce a correct, and often the same, program; same-program draws are excluded from agreement (§4),
  so memorisation lowers coverage more than it raises false agreement. FV can still be **underestimated** if memorised correct solutions dominate, so a PASS on HumanEval says less
  about fresh tasks than the same PASS on unseen tasks would. Paired differences (ladder vs 7b alone, A vs visible-only) are less affected than absolute levels.
* Our own exposure: E15 ran all 164 through the 1.5B (descriptive, §2). Nothing was selected on HumanEval in v1, v2 or this document; 3b/7b receipts on HumanEval do not exist.
* The hidden asserts and the canonical solutions are never given to a model or to judge A; the visible assert is the only test shown, as in v2.

## 10. What a PASS would and would not mean

* **Would mean**: on 160 HumanEval problems not previously used with these tiers or this verifier, one seed, the v2 per-tier policies with differential testing label candidates VERIFIED with a
  false-VERIFIED point estimate ≤ 7.5 % for 3b alone, 7b alone and the 3b → 7b ladder, each with at least 70 VERIFIED: the v2 MBPP result carries over to a second benchmark.
* **Would not mean**: that the true rate is below 7.5 % (§6: a true 7.5 % passes about half the time, a true 10 % about 1 in 5; a NOT_MET is equally weak evidence the other way);
  that the result holds on fresh tasks (contamination, §9), other seeds, longer tasks or other languages; that A is a proof of correctness ("VERIFIED is not correct"); that 14b helps
  (exploratory only); that the policies chosen after v1 are optimal. It changes no served default by itself; promotion of the 3b → 7b ladder as default stays an owner decision.
  It does not relabel v1 (NOT MET) or v2 (INCONCLUSIVE).

## 11. Preconditions for the owner go (not done by this document)

1. Owner merge of this document (registration).
2. A **v3 runner** (`scripts/autoresearch_verify/gw_h1_h2/run_gwh12_verifier_confirmation_v3.py`, to be written; the v2 runner is not edited): imports the v2 functions
   (`draw_agreeing`, `agreement`, `verify_arm`, `ladder_summary`, checkpoint, hard stop) rather than copying them; loads `GWAYA_V3_HUMANEVAL_SPLIT.json` and refuses any file whose
   sha256 is not `03aececd…b8eb`; builds each problem as an `e15_data.Problem` with `visible_tests=[visible_assert]`, `all_tests=[hidden_verdict_test]`, `setup=humaneval_setup(prompt)`,
   `messages=build_messages(prompt, visible_assert)`, and `setup` from the file; evaluates the guard as the integer comparison of §5; computes the §5 metrics and the §7 decision; and passes a `--fake` CPU wiring check plus a CPU control that the 160 canonical
   solutions are accepted by the sandbox on the visible assert and the hidden verdict. The runner's commit and its tests are reviewed before the go.
3. Kill criteria as v2: `--hard-stop-utc` required (no new problem after it; checkpoint kept; resume only with the same command, commit and file hash; progress printed as counts only, no rates);
   free VRAM below 4,300 MiB at any problem boundary, a foreign model resident, a refused or lost GPU lease, an unavailable sandbox, an uncommitted change in `scripts/`, `src/`,
   `third_party/` or this document, or an existing receipt: stop (or refuse to start). At least 10,300 MiB free VRAM at start. No threshold, floor, set, policy or endpoint changes after the run starts.

**Status note, 2026-12-22 (CPU only; no GPU, no Ollama model, no lease, no real run).** Nothing above changes; this records progress only.
* [ ] 1. Owner merge: not done.
* [x] 2. Runner written: `scripts/autoresearch_verify/gw_h1_h2/run_gwh12_verifier_confirmation_v3.py` (v2 runner imported, not edited), tests `tests/test_gwh12_confirmation_v3.py`.
  `--canonical-check` (E15 sandbox, `gate(audit=True)`): **160/160** canonical solutions pass the visible assert, the hidden verdict and the hidden asserts. `--fake` wiring check runs end to end and writes a sealed receipt (not evidence).
  **Still owed: the owner's review of the runner commit and its tests before the go.**
* [x] 3. Kill criteria implemented: hard stop (a fresh start refuses one less than 2 h ahead) with a resumable per-problem checkpoint whose header pins commit, split and
  policy; at every problem boundary the shared lease (`gwaya-v3`, re-read via `gpu_lease.py status`), free VRAM ≥ 4,300 MiB and "no model this run did not load" are checked;
  ≥ 10,300 MiB free and no resident model at start; HiveMind T4 lease; dirty-tree and existing-receipt refusals. A stop writes no receipt (resume possible);
  `--seal-aborted` writes the ABORTED receipt from the checkpoint and ends the run. Tested with mocks only, never against the T4.

## 12. Command (owner go required; do not run without it)

```bash
cd <clean checkout of the registered commit>   # socreateai-agora-hermes-node1, Ollama serving qwen2.5-coder:3b and :7b, shared lease free
/home/callensxavier_gmail_com/venv/bin/python scripts/autoresearch_verify/gw_h1_h2/prepare_humaneval_v3_split.py --check   # must print "matches ... True"
/home/callensxavier_gmail_com/venv/bin/python scripts/autoresearch_verify/gw_h1_h2/run_gwh12_verifier_confirmation_v3.py \
  --owner-t4-go --hard-stop-utc <ISO UTC, >= 2 h ahead> \
  --receipt artifacts/experiments/E_AUTORESEARCH_GWH12_VERIFIER_CONFIRMATION_V3_T4.json
# optional, only after the gating receipt exists: --exploratory-14b --hard-stop-14b-utc <ISO UTC, <= 3 h ahead>
```
