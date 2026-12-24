# GWAYA v3b (qwen3.5:9b) on HumanEval: results (2026-12-23)

Pre-registration: `docs/E_GWH12_VERIFIER_V3B_14B_PREREGISTRATION.md` (merged #1261; owner-chosen modest guard false-VERIFIED ≤ 10 %, floor 70).
Receipt: `artifacts/experiments/E_GWH12_VERIFIER_V3B_QWEN35_9B_T4_2026-12-23.json`. T4, 23 Dec 09:48 → 11:00 UTC; 160 problems; think:false; all layers on GPU.

## Verdict: MET (gating arm qwen3.5:9b PASS)
| Arm | VERIFIED | false | Rate (Wilson 95 %) | Guard 10 % |
|---|---|---|---|---|
| **qwen3.5:9b** | 107 | 8 | 7.5 % [3.8, 14.1] | PASS |
| reference qwen2.5-coder:7b-instruct (v3, not re-run) | 114 | 6 | 5.3 % [2.4, 11.0] | — |

Paired with the 7b reference: Δ false-VERIFIED rate +2.2 points [−2.8, +7.3]; Δ accepted-correct −0.056 [−0.125, +0.013]. Neither interval
excludes 0: qwen3.5:9b is not shown better or worse than the 7b. Speed: 25 tokens/s, no thinking draws.

## Decision (owner, 23 Dec)
qwen3.5:9b is the default verifier of the Hermes junior companion; qwen2.5-coder:7b-instruct stays the scientific reference.

## Not reported
The secondary arm qwen3:14b was still incomplete and was disturbed by stray Ollama calls from a test (13:20–14:02 UTC); it is not a result.
