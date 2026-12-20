# GW-H1/H2 verifier confirmation: pre-registration (2026-12-20)

Status: **registered, not run.** New document; the Stage-A receipt, `program.md` and earlier preregistrations are unchanged.

## Why
Stage A failed the false-VERIFIED guard on every tier, control included, because VERIFIED meant passing one visible assert.
The owner chose to strengthen the verifier: B (property tests), then A (differential testing).

## What was seen before registering
An exploratory offline measurement on already-used E16 candidates
(`artifacts/experiments/E_AUTORESEARCH_GWH12_VERIFIER_LAYER_OFFLINE_2026-12-20.json`). It chose nothing in the layer, which was committed before that
measurement ran (commit 831cc1d7). It can promote nothing. No problem of the confirmation set was run through a model.

The Stage-A receipt stores no candidate code, so the measurement used E16 candidates (MBPP-sanitized, n = 257). Pooled over the
three tiers (43 false and 614 true VERIFIED): B removed 1 false and lost 28 true. A could not be measured (no same-tier second
candidate is stored). A cross-tier proxy removed 22 false and lost 90 true; with B added, 23 and 108. The proxy pairs two different
models, so its errors are probably less correlated than two samples of one model: expect A to remove fewer here than the proxy did.

`ab` stays primary because it is the design the owner asked for, although the offline numbers suggest B adds little. The owner may
change the primary endpoint in a commit made before the run, not after.

Timeline: the layer was committed before the offline numbers existed. The runner, the decision rule, the 100-VERIFIED floor, the
primary endpoint and this document were committed after the numbers had been seen.

## Frozen design
* Layer: `scripts/gwaya_property_layer.py` as committed in 831cc1d7, sha256
  `a92145968a826cbec1e38638bc387d2c8bca4a01f79cb16df6b23a1f71c5fcd6` (the runner refuses any other; same value as in the offline receipt) (40 generated inputs, at least 3 usable, 10 s, 2048 MiB).
  Inputs: candidate code, prompt, visible assert, setup. Never hidden tests or reference solutions.
* Loops, models (Qwen2.5-Coder 1.5b / 3b / 7b Q4_K_M, ctx 4096), policy and seeds: as Stage A. One run, one seed.
* Second candidate for A: up to 3 further samples (T = 0.7, top_p 0.95, indices 200-202) from the original prompt; the first that
  passes the visible test (and, in the candidate arm, the wrapper audit). None found: AUDITED.
* The layer only relabels the accepted candidate. It does not change what the loop generates next.

## Set
`mbpp-train` decontaminated against the sanitized split (462), minus the 64 Stage-A `dev_ids`: **398 problems**, all used, order
shuffled with seed 20261221. `sha256(json.dumps(ids))` =
`95cca862b3c8dab78620dc1afd24ea8b2c10157911aee6fba214bad289e7c29c`. The runner refuses any other list.
MBPP-sanitized (n = 257) is not used. E15 fine-tuned on `mbpp-train` with all tests; the models here are the unmodified Ollama ones.
The base models' public pre-training may include MBPP; this run cannot rule that out.

## Endpoints and decision rule
Per tier, candidate arm against the E16 control arm. Endpoints: `visible` (Stage-A meaning), `b`, `a`, `ab` (B and A).
**Primary: `ab`.** The other three are reported as secondary and cannot promote.

Guards, thresholds unchanged:
* false-VERIFIED rate (hidden failures / VERIFIED, point estimate) <= 7.5 % (1.5b), 7.5 % (3b), 5.5 % (7b);
* pass non-regression: candidate visible pass@1 >= control - 1 point.

Added here (the owner may strike it before the run): fewer than 100 VERIFIED candidate-arm problems in a tier gives
INCONCLUSIVE for that tier, because a verifier that verifies nothing would otherwise pass the rate guard.

`primary_pass` is true only if all three tiers PASS. Also reported: VERIFIED counts, true-VERIFIED retained, Wilson 95 % intervals.
A PASS is evidence for this verifier on MBPP only; it is not a proof of correctness and does not by itself change any served default.
The receipt also counts accepted pairs whose second candidate is byte-identical: for those, A adds nothing beyond the visible test
and the generated-input run.
No threshold, layer setting or endpoint is changed after the run starts. An aborted run is reported as aborted.

## Cost (estimate from Stage-A GPU seconds, not measured)
Stage A: about 17 minutes for 64 problems. 398 problems with the extra samples: about 3 hours of T4. The lease TTL is 6 h.

## Command (owner go required; do not run without it)
From a clean checkout of a commit containing this document (the runner checks the layer hash, the problem-list hash and that
`scripts/`, `src/` and `third_party/` are clean; the receipt records the commit) on `socreateai-agora-hermes-node1`, Ollama serving the three models:

```bash
cd <checkout>
/home/callensxavier_gmail_com/venv/bin/python scripts/autoresearch_verify/gw_h1_h2/run_gwh12_verifier_confirmation.py \
  --owner-t4-go \
  --receipt artifacts/experiments/E_AUTORESEARCH_GWH12_VERIFIER_CONFIRMATION_T4.json
```

The runner keeps the Stage-A checks: hostile-AST guard, sandbox self-test, no foreign resident model, free VRAM at least
4300 + 6000 MiB, both GPU leases; it also refuses uncommitted code and an existing receipt. It writes the receipt only at the end.

CPU wiring check, not evidence: `... run_gwh12_verifier_confirmation.py --fake --receipt /tmp/fake.json`.

## Amendment 1 (2026-12-20, before any run)
The owner chose the primary endpoint after reading the offline numbers (B removed 1 false VERIFIED and lost 28 true ones):
**primary endpoint is `a`** (differential testing alone). `ab`, `b` and `visible` stay secondary and cannot promote.
The 100-VERIFIED floor stays. Thresholds and everything else above are unchanged.
The run is started under `timeout` so that it ends before the 17:00 UTC night queue (hard stop at 16:30 UTC); a run stopped by that
timeout writes no receipt and is reported as aborted, not rerun with changes.
