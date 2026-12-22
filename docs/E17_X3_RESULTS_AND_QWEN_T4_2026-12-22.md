# E17 (JEPA-X³ good views): X3-0 baseline and X3-2 results; Qwen capacity on the T4 (2026-12-22)

Pre-registration: `docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md` with Amendments 1 and 2 (rules applied as written, nothing changed after
the results). Receipts: `artifacts/experiments/E_JEPAX3_GOODVIEWS_X3_0_BASELINE_2026-12-22.json`,
`E_JEPAX3_GOODVIEWS_X3_2_2026-12-22.json`, `E_QWEN_T4_CAPACITY_2026-12-22.json`. The owner authorised X3-2 on 21 December.

## X3-2: verdict NOT_MET

Three arms × three seeds, 1,500 steps each, same initialisation per seed; validation used once (checkpoint selection), test once.
Test set: 120 unseen unitary classes; chance R@1 = 0.0004.

| Metric (test, mean of 3 seeds) | A: good views | B: bad views | C: surface-matched wrong-world positives |
|---|---|---|---|
| R@1 | **0.173** (seeds 0.200, 0.172, 0.146) | 0.057 | **0.175** (0.155, 0.206, 0.163) |
| R@5 | 0.530 | 0.133 | 0.540 |
| MRR | 0.339 | 0.106 | 0.346 |
| RankMe | 16.8 | 19.8 | 17.0 |
| H3 cross-rendering R@1, class level (secondary) | 0.227 | 0.021 | 0.275 |
| Nuisance probe, gate set / style (lower is better) | 0.71 / 0.34 | 0.94 / 0.82 | 0.80 / 0.25 |

| Gate | Rule | Result |
|---|---|---|
| G1 main | R@1(A) − R@1(B) ≥ +0.10, CI lower bound > 0 | **pass**: +0.115 [0.088, 0.141] |
| G2 control | R@1(A) − R@1(C) ≥ +0.05, CI lower bound > 0 | **fail**: −0.002 [−0.022, 0.018] |
| G3 no collapse | RankMe(A) ≥ 0.5 × RankMe(B) | pass (16.8 vs 19.8) |
| G4 consistency | A − B > 0 on all 3 seeds | pass (+0.139, +0.119, +0.088) |

Rule: G1 or G2 fails ⇒ **NOT_MET**.

**Reading.**
- Training on oracle-verified pairs beats training on bad views by a clear margin (G1), with no collapse. But the control arm C, whose
  positives match the surface statistics without being the same unitary, does just as well (G2). The gain over B is therefore not shown
  to come from the oracle equivalence: pairing with surface-similar positives explains it.
- Amendment 2, A7 (reported, not a gate): R@1(A) must exceed the best surface baseline by 0.10. The gate-multiset baseline scored
  R@1 = 0.680 on the validation split (G0''); arm A reaches 0.173 on test. The trained encoder is **far below counting gates**.
  The two numbers come from different splits, so this is an indication, not a matched comparison; it points the same way as G2.
- Nuisance: A encodes less style than B but more gate-set information than C would need; H3 favours C.

**Run history.** The first launch at 08:55 UTC was premature (the orchestrator accepted a per-seed partial X3-0 receipt; the trainer only
waited for the GPU lease; fixed in PR #1252). The launch at 14:05 UTC crashed before training: `--device cuda` (the trainer's default)
has no index and `torch.cuda.set_per_process_memory_fraction` rejects it. Relaunched once at 14:34 UTC with `--device cuda:0`, no code
change; finished 16:43 UTC, rc 0. The default should become `cuda:0` (follow-up; the trainer's `check_x3_0` also accepts any JSON and
should require the complete receipt, as the orchestrator now does).

## X3-0 baseline (precondition of X3-2): BASELINE_RECORDED

The quantum 7B NF4 checkpoint on the 48-task X3 bank, 5 seeds, 8 samples, two turns. Composite X3-0 mean **31.23** (seeds 28.78, 32.15,
34.52, 31.56, 29.12); turn-1 pass@8 0.17 to 0.29; turn-2 repair 0.23 to 0.29; oracle sample pass rate 0.083 to 0.096; sym R@5 0.844.
Wall 6.6 h (the 07:00 UTC start failed after 2 min on an empty dataset cache in the frozen checkout; relaunched at 07:27 UTC with
`HF_DATASETS_CACHE` set, no code change).

## Qwen on the T4 (capacity only, not quality)

Ollama 0.34.1, ctx 4,096, 160 generated tokens, two prompts, VRAM floor 4,300 MiB kept throughout (min free 5,453 MiB).

| Model | Layers on GPU | Model VRAM | tokens/s | Note |
|---|---|---|---|---|
| `qwen2.5-coder:14b` (Q4, 9.0 GB) | 30 | 7,283 MiB | 2.1–3.1 | first load 213 s |
| `qwen2.5-coder:14b` | 40 | 9,458 MiB | 3.9–4.6 | 79 % of the weights on GPU; the rest cannot fit under the floor |
| `qwen3.8:27b` (Q4_K_M, 17 GB, Apache 2.0) | 14 | — | — | **load failed: Ollama HTTP 500**, cause not identified |
| `qwen4:35b-a3b` | — | — | — | not tried: 37 GB, above this VM's RAM + VRAM |

Caveat: six CPU cores were busy with another computation during the measurement, so the CPU-side speed is probably understated.
Re-measure on an idle CPU, and read the Ollama server log for the 27B failure, before any model choice.

## What changes in the plan
- JEPA-X³ as pre-registered is **not supported**: no evidence that oracle-verified views beat surface-matched pairing, and the encoder is
  well below a gate-counting baseline. A next attempt needs a design in which surface statistics cannot do the work (for example
  positives that differ in gate multiset), pre-registered with modest thresholds as the owner asked, and compared with the surface
  baselines on the **same** split.
- GWAYA's model choice: 14B is usable on the T4 only partly offloaded (about 4 tokens/s); 27B is not yet shown to load.
