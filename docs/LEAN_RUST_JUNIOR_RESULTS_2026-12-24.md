# Lean A, Rust A and the junior companion's first real tests: results (23–24 Dec 2026)

All verdicts below apply the pre-registered rules unchanged. Receipts: `artifacts/experiments/E_LEAN_RUST_*` and `E_JUNIOR_FIRST_TEST_*`.
Lean B (MET) is reported in `docs/LEAN_B_RESULTS_2026-12-23.md` (#1266).

## 1. Lean/Rust night chain (`docs/E_LEAN_RUST_EXTENSION_PREREGISTRATION.md`, guard 20 %)

| Step | Verdict | Figures |
|---|---|---|
| Lean A red-team | pass | exit 0 |
| Lean A pilot (24 miniF2F-valid) | pilot only | coverage 62.5 % [42.7, 78.8]; projection P(VERIFIED ≥ 40) = 1.0 |
| **Lean A test (244 miniF2F-test)** | **MET** | 94 VERIFIED (38.5 % [32.6, 44.8]); 1 false (gate 3, banned text: `mathd_numbertheory_150`) = 1.1 % [0.2, 5.8]; guard `1000·false ≤ 200·VERIFIED` holds |
| **Rust A (155 humaneval-rs, qwen2.5-coder:7b-instruct)** | **MET** | 148 VERIFIED (coverage 95.5 %), 22 false = 14.9 % [10.0, 21.5] ≤ 20 %; accuracy 81.3 % |
| Rust seed generation | FAILED | first Ollama call timed out at 120 s (it also loads the model); fixed in #1267 (900 s first call). Rust labelling and Rust B were skipped; one relaunch is planned. |
| Rust B (relaunch, 24 Dec 08:50–11:58 UTC) | **NOT_MET** | seed 1 −0.004 [−0.055, +0.052] vs base 0.743; seed 2 +0.110; seed 3 +0.002. See `docs/RUST_B_RESULTS_2026-12-24.md`. |

Reading: the GWAYA verifier pattern transfers to Lean (very few false accepts, modest coverage) and to Rust (high coverage, false
rate close to the modest 20 % bar; the CI upper bound 21.5 % is above it, so Rust A is a pass at the point estimate only).

## 2. Junior companion, first real tests (`docs/E_JUNIOR_COMPANION_FIRST_TEST_PREREGISTRATION.md`)
40 new requests per domain (quantum from the owner's QuantumComputing repo, bio new), one domain at a time, generator qwen3.5:9b,
GWAYA verifier, JEPA-X² DPO v4 judge, frontier escalation stub. Amendment 4 (23 Dec, before bio): CORRECT / CORRECTABLE / WRONG,
modest rule PASS iff (correct + correctable)/n ≥ 0.20 and wrong / junior answers ≤ 0.20 (≥ 10 answers); judge precision quantum 0.80,
bio 0.70; generation limit 2048 tokens (run 1 used 512).

| Run | Verdict | Junior answers | Useful (correct + correctable) | Wrong | Old false-accept | Escalated | Length stops |
|---|---|---|---|---|---|---|---|
| Quantum run 1 (old rules, 512 tokens, judge 0.60) | **FAIL** | 15 / 40 | 13 correct (32.5 %) | 2 | 13.3 % > 10 % | 25 | 91 / 155 calls |
| Bio (A4, judge 0.70) | **PASS** | 26 / 40 | 26 (65 % [49.5, 77.9]) | 0 [0, 12.9 %] | 0 % | 14 | 0 / 89 |
| Quantum run 2 (A4, judge 0.80) | **PASS** | 14 / 40 | 13 + 1 (35 % [22.1, 50.5]) | 0 [0, 21.5 %] | 7.1 % | 26 | 26 / 121 |

Run 1 stays FAIL; re-read with the Amendment-4 classes (reported only) it would have been 13 correct, 1 correctable, 1 wrong.
VRAM floor kept in every run (lowest free 7,351 MiB). Median latency per request: bio 53 s, quantum run 2 82 s (max 519 s).

### What we learned
1. **The 512-token generation limit was the main cause of run 1's escalations** (91 of 155 calls cut). At 2048 tokens bio has no
   cut and quantum 26 of 121.
2. **The judge has not yet vetoed anything on its score.** In bio and quantum run 2, all 3 vetoes per run come from the judge's
   512-token serving cap (`too_long`): in bio this removed GWAYA's only false accept (`jb_hwe_chi_square`), by length; in quantum
   run 2 it removed 3 correct answers. The PASS verdicts rest on GWAYA plus the hidden tests; the judge's added value is not shown.
3. **GWAYA is the bottleneck in quantum**: 23 of 40 requests escalated because no candidate passed GWAYA (bio: 11 of 40).
4. The junior already handles 35 % (quantum) to 65 % (bio) of these simple requests with 0–1 wrong answers, inside or above the
   owner's 20–40 % target; 40 simple tasks per domain, wide intervals.

### Possible improvements (to confirm with a pre-registered test, modest thresholds)
- **Judge:** raise its serving cap to ~1024 tokens, then re-measure and recalibrate on inner-val only.
- **GWAYA, more in-domain training (owner, 24 Dec):** if a diagnostic confirms that the quantum escalations come from the generator
  (no correct candidate among the draws) rather than from the verifier rejecting correct code, train GWAYA's generator on more
  quantum data (distillation from the frontier answers of escalated tasks, verified by the same hidden tests). To confirm first:
  re-run the escalated quantum tasks' candidates against the hidden tests (CPU) and count correct-but-rejected vs. no-correct-candidate.
- Keep the 2048-token generation limit; check that a repair round still fits in the 4096 context.
