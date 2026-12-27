# PREREG — micro-slot 5 (HiveMind PR #1305 @ `ae64d0b6`, `t4_job: gwen`)

Frozen 2026-12-27 before any run of this probe.

## 0. What the PR contract asks and what this slot can actually decide

`artifacts/experiments/PREREG_T4_MICRO_SLOT5_GWEN_2026-12-26.json` (file sha256
`53df120f91fb947ca65da893a705d1c03c9edb90a28c8f7126454c4b168792ab`, `config_sha256` verified) asks for:
*"Verify GwenLaya / GWAYA v3-v4 sub-4GB co-residency & P0 null-space checkpoint on real Tesla T4 CUDA"*, gates
`backend_must_be: cuda_t4`, `peak_cuda_allocated_mib_gt: 0`, `false_accept_rate_pct: 0.0`,
`min_free_vram_mib_observed_ge: 4300`.

**`false_accept_rate_pct: 0.0` is not decidable in a 15-minute slot and is NOT claimed here.** A false-accept rate of
exactly 0 cannot be established from a finite sample: with `k = 0` false accepts out of `n` VERIFIED candidates the
one-sided 95 % upper bound is about `3/n`. Micro-slot 1 measured `0/14` VERIFIED on 2026-12-27, i.e. an upper bound of
about `0.21` — three orders of magnitude away from "0.0 %". Nothing a 15-minute slot can run moves that. The gate is
reported with its Wilson interval and labelled **not decidable at this n**.

**The exact sub-4GB stack of PR #1303 cannot be measured: its models are not on this host.** Of
`SUB4GB_MODEL_CATALOG`, `qwen3_1p7b` (`qwen3:1.7b`), `qwen3_4b` (`qwen3:4b`) and `smollm3_3b` (`smollm3:3b`) are **not
pulled** (checked against `/api/tags`, 49 tags, 2026-12-27); `phi4_mini_flash_reasoning` is not an Ollama model at all.
So this slot measures the **co-residency of the models that do exist** and that the junior loops actually use, which is
the question #1303's merged Layer-3 guard answers today from *catalogue constants* rather than from measurement.

## 1. What this slot does decide

PR #1303 (merged 2026-12-27 as `9aae7751`) computes its VRAM plan from two constants: a `6,465 MiB` generator and
`450 MiB` of ambient overhead. Both are *estimates copied from a Loop-1 note*, not measurements made by that code.
This slot replaces them with measurements on the real card, phase by phase, with the floor enforced at 1 s resolution.

| phase | resident models | measured |
| :--- | :--- | :--- |
| P1 | `qwen3.5:9b` (the junior-loop generator) at `num_ctx = 8192`, then `4096` | `size_vram`, `gpu_fraction`, nvidia-smi peak above baseline, minimum free VRAM, tokens/s |

`8192` runs **first** on purpose: P2 and P3 use `4096`, so the pre-load prediction for P2 must be read with the
generator back in its `4096` state, not inflated by an `8K` KV cache that no later phase holds.
| P2 | P1 + `callensxavier/gwaya-agora-p0-dpo:3b-q8_0` (the GWAYA v3 DPO planner, `P_0` null-space trained) | co-resident peak and free minimum |
| P3 | P2 + `qwen2.5-coder:1.5b` (the micro-router tier of the GWAYA ladder) | three-model co-resident peak and free minimum |

Every phase issues a **real generation** on every resident model, so the figures include the KV cache that a loaded
but idle model does not allocate.

## 2. Fixed inputs

| input | value |
| :--- | :--- |
| PR head (pinned; the probe refuses any other) | `ae64d0b66299f33de2024cc8e76d669773062749` |
| Ollama endpoint | `http://127.0.0.1:11434`, read plus `generate` only; the probe loads **only** the three models above and unloads **only** what it loaded |
| prompts | 3 fixed prompts, listed verbatim in the probe and hashed into the receipt |
| generation | `num_predict = 64`, `temperature = 0`, `seed = 20261227`, `keep_alive = "5m"` |
| catalogue values under test | generator `6,465 MiB`, ambient `450 MiB`, micro-router `1,550 MiB` (PR #1303 `SUB4GB_MODEL_CATALOG` / `HardwareProfile`) |
| T4 | `15,360 MiB` total, floor `4,300 MiB` free at all times |

## 3. Registered bars and controls

| # | measure | registered bar | can it fail? |
| :--- | :--- | :--- | :--- |
| G1 | measured `qwen3.5:9b` peak above baseline at `num_ctx = 8192` vs the catalogue `6,465 MiB` | within `+/- 10 %` | yes — the point of the measurement |
| G2 | measured ambient VRAM as `total - free` at baseline, nothing of ours loaded, vs the catalogue `450 MiB` | within `+/- 200 MiB` | yes |
| G3 | P2 co-residency (generator + GWAYA v3 planner) | minimum free VRAM `>= 4,300 MiB` over the phase's own 1 s samples **and** both models resident at the same time with `gpu_fraction >= 0.999` | yes |
| G4 | P3 co-residency (generator + planner + micro-router) | the same, for all three | yes — see the note below: **expected `false`** |

`total - free`, not nvidia-smi `used`: on this idle T4 `used` reads `3 MiB` while `total - free` reads about `451 MiB`.
PR #1303's arithmetic subtracts the memory a model cannot have, which is the second quantity. Comparing `used` to the
catalogue would wrongly report its `450 MiB` constant as refuted when it is in fact close to right.

**Co-residency must be shown, not inferred from free memory.** Ollama evicts a resident model to make room for the next
one. After an eviction free VRAM goes *up*, so a bar written only on free memory would score the eviction as a pass.
Each phase therefore records which models are resident with `gpu_fraction >= 0.999` at that moment; if an expected
model is missing, the phase's bar is `false` with reason `not_co_resident`, whatever the free memory says.

**G4 is registered as expected-`false` by arithmetic, and the probe is honest about that.** Loading the micro-router
needs `4,300 + 1.20 x 940 = 5,428 MiB` free, so generator + planner must sit at or under about `9,481 MiB`; their
weight files alone total `9,381 MiB` before any KV cache. So the predicted outcome is a refusal to load, scored
`G4 = false`. It is kept as a registered measure because the *margin* is the useful number (it says how much a 3-model
sub-4GB stack is short by on a 15 GB card), not because the direction is in doubt. Saying this up front is the point:
an outcome-fixed gate presented as a test is the defect this review lineage raised on #1288.

**The floor is obeyed, not probed.** Before each of P2 and P3 the probe reads free VRAM and the next model's size and
refuses to load it when `free - 1.20 x size < 4,300 MiB`. A refusal is recorded in `B_models_not_loaded` and **scores
that phase's bar as `false`** — a predicted breach is the answer to the co-residency question, and the card is never
taken below the floor to obtain it. The 1 s sampler and its abort stay as the second line of defence.
| C1 | **CPU-offload control**: `gpu_fraction = size_vram / size` for every resident model | `>= 0.999` for all | yes — below that the model is partly on CPU and any "it fits" verdict is false although nothing crashed |
| C2 | **work control**: every resident model answers with `eval_count > 0` and `eval_duration > 0` | all | yes — a loaded-but-unused model under-reports the footprint |
| C3 | **return-to-baseline control**: after unloading everything this probe loaded, nvidia-smi used must come back to the baseline within `300 MiB` | yes | yes — a failure means another process moved during the run and the numbers are not attributable |
| C4 | device really used | `cuda_active` derived from nvidia-smi delta `>= 200 MiB` **and** every Ollama model reporting `size_vram > 0` | yes |
| C5 | wall | `<= 900 s`, internal budget `840 s` | yes |

## 4. Kill criteria (reported as KILLED, not as a result)

1. No CUDA evidence.
2. Free VRAM below `4,300 MiB` at any 1 s sample — this should not happen, because the pre-load prediction above
   refuses the load first; if it does, the phase that caused it is named and the receipt is sealed as ABORTED.
3. Wall above `900 s`.
4. C1 or C2 false for any resident model.
5. C3 false.

## 5. Refusals before any GPU work (exit 75 retry, exit 4 needs a human)

`~/ops/PAUSE`; outside 07:00-16:00 UTC or less than 16 min before 16:00; shared GPU lease held; HiveMind `t4_gpu.lock`
held; **any** Ollama model already resident (the probe will not measure co-residency next to a model it did not load,
and will not unload another job's model); free VRAM below `4,300 + 7,000 MiB` at the start; PR head moved; checkout
dirty; the contract's `config_sha256` not matching its body; any of the three model tags missing from `/api/tags`.

## 6. Named as missing, not measured

- `qwen3:1.7b`, `qwen3:4b`, `smollm3:3b`: not pulled; PR #1303's planner/judge tiers cannot be measured on this host.
- `GwenLaya`: present in HiveMind only as prose and one fail-closed gate test (`tests/test_s35_02_gwaya_laya_failclosed_gate.py`,
  `ROADMAP.md`, `third_party/gwaya/PROVENANCE.md`); no weights and no runnable GwenLaya model exist on this host, so the
  contract's "GwenLaya" half cannot be verified at all. Reported, not attempted.
- The "`P_0` null-space checkpoint" half: `callensxavier/gwaya-agora-p0-dpo:3b-q8_0` is a GGUF export, so the raw
  `lora_A` / `lora_B` tensors needed for `||scale*B(A V_0^T)||` are not reachable through Ollama. Reported, not attempted.
