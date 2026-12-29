# JEPA-X⁴ × GWAYA v0 (Stage-0 safe interlock) for Hermes Agora: release specification

Status: **proposal for the owner, written 2026-12-21 before any end-to-end run.** Nothing here is a result. The evaluation that decides what ships is
pre-registered in `docs/E_X4_GWAYA_E2E_PREREGISTRATION.md` and run by `scripts/x4_gwaya_e2e_eval.py`.
Thresholds in this file are proposals; the owner may change them in a commit made before the test split is scored, never after.

## 1. What is being released

A **local, open-weights, verify-before-trust coding assistant** that Hermes Agora reaches through an OpenAI-compatible endpoint on the same machine.
The product is the *stack*, not a new model: every model in it is an unmodified open-weight base unless a LoRA adapter passes its own gate (§5).

```
Hermes (OpenAI-compatible client)
  -> gateway  scripts/gwaya_lite.py serve   (loopback, verdicts VERIFIED / AUDITED / UNVERIFIED / FAILED)
       -> JEPA-X4 router (JX-H4 compact head, CPU)  [arm T]
            -> specialist: base Qwen2.5-Coder 1.5b -> 3b -> 7b ladder (Q4_K_M, Ollama)   [arm R]
               or a promoted LoRA adapter (only with a MET held-out receipt)             [arm U]
       -> GWAYA judge: zero-stub/AST audit + wrapper + e15 sandbox,
          plus differential testing "A" (scripts/gwaya_property_layer.py)                [arm S]
  interlock: src/hivemind/jepa/gwaya2_jepax4_interlock.py, mode STAGE0_SAFE_INTERLOCK (unchanged, not weakened)
```

### 1.1 Components and versions (to be pinned in the model card at release; values below are what the evaluation pins)

| Component | Source of truth | Pin |
|---|---|---|
| Gateway + E16 loop | `scripts/gwaya_lite.py`, `scripts/e16_ollama.py`, `scripts/e15_gate.py` | git commit of the release; ladder `1.5b,3b,7b`, ctx 4096, 3 repair rounds, 2 samples at T = 0.7 / top_p 0.95 |
| Base models | Ollama tags `qwen2.5-coder:1.5b`, `qwen2.5-coder:3b`, `qwen2.5-coder:7b-instruct` (Q4_K_M) | model digests recorded by the harness receipt (`ollama list`) |
| GWAYA judge A | `scripts/gwaya_property_layer.py`, sha256 `a92145968a826cbec1e38638bc387d2c8bca4a01f79cb16df6b23a1f71c5fcd6` (40 generated inputs, ≥ 3 usable, 10 s, 2048 MiB; up to 3 extra samples at indices 200–202) | the layer hash; B (property tests) is **not** part of v0 |
| Router | `scripts/autoresearch_verify/jx_h4/routing_policy.py` + `src/hivemind/jepa/autoresearch_verify.py` (`CompactRoutingHead`); `len(JEPA_X_SPECIALIST_REGISTRY) == 11` is asserted | hash of `routing_policy.py`; the head is trained at start-up on the committed `TRAIN_EXAMPLES` (closed-form, < 0.1 s) |
| Adapters | `src/hivemind/jepa/heldout_adapter_gate.py` registry | none promoted today; list adapter dir hash + receipt hash when one is |
| Interlock | `src/hivemind/jepa/gwaya2_jepax4_interlock.py` | `STAGE0_SAFE_INTERLOCK`, vendored GWAYA Stage-0 gate untouched |

### 1.2 Integration work that does not exist yet (honest gap list)

The shipped gateway today runs the R arm only. v0 as defined here additionally needs, as separate reviewed PRs, **before** the release candidate is built:
(a) a gateway option that applies judge A to an accepted candidate and downgrades an unconfirmed one to AUDITED (the harness implements exactly this relabelling, `Runner.judge_a`);
(b) a gateway option that calls the JX-H4 router and records the routed specialist in the `gwaya` response field (with no promoted adapter it must not change generation);
(c) a loader that serves a promoted adapter through Ollama (a `Modelfile` with `ADAPTER`) and refuses one that `load_promotable_adapter` rejects.
The harness evaluates the *same logic* from its own code path; the release candidate must be shown to match it on dev (same verdict per problem) before the test split is touched.

## 2. What is claimed

Each line is conditional on the pre-registered test result; the model card states the measured value or states that the gate failed.

1. A VERIFIED answer from the stack means *"the stub/AST audit is clean, the visible test passed in the e15 sandbox, and an independently sampled second candidate agreed with it on generated inputs (judge A)"*. Its measured false-VERIFIED rate on a fresh, once-scored MBPP-style set is X % (Wilson 95 % [lo, hi]).
2. The stack abstains (AUDITED / FAILED / UNVERIFIED) instead of guessing; the abstain rate and the share of correct answers lost to abstention are reported.
3. It runs on one 8 GB-class GPU (largest tier ~5.5 GB at ctx 4096), local Ollama only, with no network call and no frontier fallback.
4. The router sends domain prompts (quantum, biology, Rust/Verus, security …) to the right specialist at rate Y (measured on held-out prompts) and does **not** divert generic Python prompts to a specialist at rate above Z.

## 3. What is explicitly NOT claimed

* **Not "correct".** VERIFIED is not a proof. In the E16 measurement 5–7 % of VERIFIED answers failed hidden tests; in the GW-H1/H2 confirmation (MBPP-train, n = 398 per tier) a visible-test-only verdict had 11.2 / 11.7 / 6.8 % false-VERIFIED (1.5b / 3b / 7b).
* **Verifier confirmation (GW-H1/H2) is NOT MET.** Judge A lowered false-VERIFIED to 8.3 % (1.5b; limit 7.5 %), 4.3 % (3b) and 4.5 % (7b; limit 5.5 %). The 1.5b tier failed its limit; the candidate policy lost about 3 points of pass@1 on 7b; B (property tests) added nothing. v0 may ship judge A **only** if the end-to-end gate (§5) passes on the pooled ladder; the card must say the per-tier confirmation was not met.
* **No improved JEPA-X⁴ weights.** Prompted DPO v1's held-out MET (one seed) was **not reproduced** on the corrected data: v2 quantum +0.107 over base but below a length-only score, bio no effect. No adapter is promoted. "Improved JEPA-X⁴" in v0 means *routing + the verify loop*, not a better specialist model.
* No X³ result; no claim from E7b-1 (running); no claim about open-weight autonomy (that test is weak); no claim outside Python/MBPP-style single-function tasks for the end-to-end numbers. Rust/Verus and C (shield) items are not scored end to end in v0.
* The sandbox is not GWAYA's Bubblewrap oracle and has no seccomp filter (see `docs/community/GWAYA_LITE_ASSISTANT.md`); the gateway has no authentication on loopback.
* No Stage-1 convergence: the interlock stays `STAGE0_SAFE_INTERLOCK`. Nothing in v0 unlocks `STAGE1_FULL_CONVERGENCE`.

## 4. Model-card skeleton (fill from the receipts only)

```
# JEPA-X4 x GWAYA v0 (Stage-0 safe interlock)         release: <git sha>, <date>
Status: <SHIPPED components / BASE-ONLY components, per §5>
Intended use: local coding help for Hermes Agora, python single-function tasks, with verdicts.
Components: <table of §1.1 with hashes and Ollama digests>
Evaluation (pre-registered, test split scored once; receipt sha256 <...>):
  Set: MBPP full-test minus sanitized-test, n_test = <162>, ids sha256 <...>.  Contamination: public pre-training may include MBPP.
  | arm | accepted-correct rate [95 % CI] | false-VERIFIED rate [Wilson 95 %] | abstain rate | GPU s / problem | median latency s |
  | R base ladder + E16 loop | ... | ... | ... | ... | ... |
  | S + judge A              | ... |
  | T + router               | ... | (identical generation to S when no adapter is promoted)
  | U + adapters             | NOT RUN (no promoted adapter)  or  ...
  Paired deltas (bootstrap 95 %): S-R, T-S, U-T.   Router: accuracy on <n> domain prompts [CI]; generic-code over-routing [CI].
Component gates: <PASS / FAIL / INCONCLUSIVE per component with the rule that decided it>
Known failures: <examples of VERIFIED-but-wrong from the receipt; the 1.5b tier false-VERIFIED; abstention cost>
Not measured: <§3 list>
Limits: Python only; ctx 4096; ~5.5 GB VRAM for 7b; loopback only, unauthenticated; sandbox is not seccomp-filtered.
Reproduce: python scripts/x4_gwaya_e2e_eval.py ... (commands from the pre-registration).  Receipts: artifacts/experiments/E_X4_GWAYA_E2E_*.json
```
Only numbers copied from a receipt may appear. A number without a CI is not allowed in the card.

## 5. Release rule

A component ships **only if it passes its pre-registered gate on the once-scored test split**; otherwise the *base* component ships and the card says so in its first lines.

| Component | Ships if | Else ships |
|---|---|---|
| Base ladder + E16 loop (R) | always (it is the baseline); the card reports its measured false-VERIFIED | n/a |
| Judge A (S) | S gate PASS (pre-registration §6) | R with the VERIFIED caveat: "VERIFIED = visible test passed, ~11 % can be wrong" |
| Router (T) | T gate PASS | no router: Hermes picks the model; default specialist = ladder |
| Adapter k (U) | its held-out receipt is MET **and** U gate PASS **and** FV(U) ≤ FV(T) | the base model of that adapter |
| Interlock | unchanged | n/a |

INCONCLUSIVE counts as "does not ship". A gate is never re-run on the test split; a failed gate is reported as failed.
No adapter may be merged, renamed or re-trained between its gate receipt and the release (hashes must match, `load_promotable_adapter`).

### 5.1 Owner exception of 29 December 2026: S3 released as an experimental configuration

The owner decided to release arm S3 (judge A, plus a 7b cross-check of the answers of the smaller models; amendment 3) **although it fails its gates**.
The owner's reasons: the results are good enough to build on, about 12 % is within reach, and larger models are the next step. It ships **as experimental, not as validated**, and the card says so in its first lines:

> **Experimental.** On 160 HumanEval problems, run once, S3 accepted 124 answers. 12.9 % of them were wrong (95 % interval 8.1–19.9), against 20.5 % for the plain ladder.
> It FAILED the owner's 7 % ceiling (amendment 5) and kept only 0.79 of the ladder's correct answers (lower bound; the rule asks for 0.80).
> VERIFIED does not mean correct: about 1 in 8 is wrong. Receipts: `E_X4_GWAYA_E2E_HUMANEVAL_TEST_S3_RUN2.json`, `E_X4_GWAYA_E2E_DEV_S3_2026-12-28.json`.

The release rule above is otherwise unchanged. This exception does not apply to any other component.

## 6. How Hermes points at it

Everything is local; there is no frontier fallback anywhere in this stack (the harness refuses any non-loopback URL and the receipt records `frontier_fallback: false`).

1. Ollama on loopback with the three base tags pulled (owner action). Do not point anything at a remote Ollama.
2. Start the gateway (loopback, no auth): `python3 scripts/gwaya_lite.py serve --host 127.0.0.1 --port 8099 --ladder 1.5b,3b,7b --ctx 4096` (plus the judge/router options of §1.2 once merged).
3. Hermes, as an "OpenAI-compatible provider" (field names vary by Hermes version; check its current documentation):
   * base URL: `http://127.0.0.1:8099/v1`  (env form: `OPENAI_BASE_URL=http://127.0.0.1:8099/v1`)
   * model id: `gwaya-lite`
   * API key: any non-empty placeholder (the loopback gateway has no auth; never put a real key here)
   * disable any provider fallback / "escalate to hosted model" setting; keep streaming optional (the gateway only chunks the final text).
4. Tests: Hermes passes the visible test as a fenced ```` ```tests ```` block in the last user message (or `gwaya.tests`); without a test the best possible verdict is AUDITED, never VERIFIED.
5. Hermes must show the verdict and the `gwaya` field to the user and must not treat AUDITED/FAILED/UNVERIFIED output as verified.
6. GPU etiquette on the shared T4: real runs take the shared lease (`/mnt/disks/disk-socrateai-local-1/gpu_lease/gpu_lease.py`) and keep ≥ 4,300 MiB VRAM free; the gateway's residency manager never evicts a foreign model (it raises instead).

## 7. Out of scope for v0 (candidates for v1)

Re-trained adapters with a length-controlled, multi-seed gate; judge B; an escalate-on-A-rejection ladder (done since: arm S2, then S3; see §5.1 and §8); end-to-end scoring for Rust/Verus and C; authentication and a seccomp-filtered sandbox for non-loopback exposure.

## 8. Saved for later (owner, 29 December 2026)

1. **Bring S3 towards 12 % wrong and below.** On HumanEval, 15 of the 99 accepted 1.5b answers stay wrong after the 7b cross-check: the 7b sample often agrees with a wrong answer.
   Candidates:
   - a cross-check that compares outputs on more generated inputs;
   - two 7b samples that must both agree;
   - removing the 1.5b from the code ladder (v3: the 3b alone was already 12.5 %).
2. **Larger models.**
   - Generate with the 7b (v3: 5.3 % wrong when the 7b is used alone) and use a 14b (or a Qwen 3 model of similar size) as the cross-check.
   - The ladder stays within the T4's VRAM rule: at least 4,300 MiB free.
3. **Fresh problems first.** MBPP and HumanEval are both used up for selection. The next gated test needs a problem set that has never been scored, with its own pre-registration and a ceiling set before the run.
