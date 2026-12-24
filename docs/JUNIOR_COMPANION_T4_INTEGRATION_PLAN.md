# Junior companion on one Tesla T4: GWAYA verifier + JEPA-X² DPO v4 judge (integration plan, 2026-12-23)

Status: **plan and CPU code only. Nothing here has run on the GPU.** No model was loaded, no Ollama call was made, no lease was taken.
Code: `src/hivemind/jepa/junior_companion_t4.py` (scheduler, mocks only), `src/hivemind/jepa/dpo_v4_adapter_registration.py` + `scripts/register_dpo_v4_adapters.py` (registry), tests `tests/test_junior_companion_t4.py`.
Every threshold marked **PROPOSAL** is for the owner to accept or change before the first real run.

## 1. Goal

Hermes gets a *junior companion* on the single T4 of `socreateai-agora-hermes-node1`.
The junior takes development and simple tasks.
It answers only when the GWAYA verifier accepts the answer and, where it applies, the JEPA-X² judge agrees.
Everything else goes to the frontier expert.
The owner's target is that the junior handles 20–40 % of tasks with an accepted-correct answer.
Frontier-solved, verified tasks become training data for the junior (distillation, §7).

## 2. VRAM numbers used, and where each comes from

| Item | MiB | Measured? | Source |
|---|---|---|---|
| T4 total | 15,360 | yes | E16 report `environment.gpu.memory_total_mib` |
| Free with nothing resident | **14,912** | yes | `E_QWEN_T4_CAPACITY_2026-12-22.json` `gpu_before`; DPO v4 trainer receipt `live_free_vram_mib_at_start` |
| Floor (always free) | **4,300** | rule | AGENTS.md §1; `t4_gpu_lease.FLOOR_MIB`; `gwaya_jepa_x2_bridge.T4_MIN_FREE_VRAM_MIB` |
| **Budget for resident models** | **10,612** | derived | 14,912 − 4,300 |
| `qwen2.5-coder:7b`, ctx 4096 | 5,483 | yes | E16 report H16a (ctx 8192: 6,387) |
| `qwen2.5-coder:3b`, ctx 4096 | 2,713 | yes | E16 report H16b |
| `qwen2.5-coder:1.5b`, ctx 4096 | 1,651 | yes | E16 report H16b |
| `qwen2.5-coder:14b`, `num_gpu` 40 | 9,459 | yes | capacity receipt (min free 5,453) |
| `qwen3.5:9b`, `num_gpu` 999, ctx 4096 | **6,293** | yes | v3b capacity probe (`E_GWH12_VERIFIER_V3B_QWEN35_9B_T4.json`: free 14,912 → min 8,619 MiB); was a ~7,100 estimate before 23 Dec afternoon |
| JEPA-X² judge (Qwen2.5-Coder-7B-Instruct NF4 + LoRA, transformers) | 7,000 | **no** | `--need-mib` default of `dpo_v3_sweep.py` / `dpo_v4_run.py`, labelled there "UNMEASURED". It is a **training** budget (optimizer state, gradient checkpointing). Inference without gradients should be lower, but `completion_mean_logp` builds fp32 logits of up to 512 × ~152k vocab (~300 MiB), so it is not negligible. The trainer receipt's `min_free_vram_mib: 4300` is the configured floor, not an observed minimum |

The scheduler adds a **1,000 MiB margin** (`UNMEASURED_MARGIN_MIB`) to every unmeasured footprint at admission.

**Conclusion: the generator and the judge cannot both be resident.**
7b + judge = 5,483 + 7,000 = 12,483 > 10,612.
9b + judge ≈ 14,100 > 10,612.
Only the 1.5b (1,651) would fit next to the judge budget, and that generator is too weak for this role.
The 3b would need 2,713 + 8,000 = 10,713 with the margin, which does not fit either.

## 3. Residency policy (implemented in `JuniorCompanionT4.run_batch`)

1. **One GPU model at a time.** Hermes tasks are queued and served in **batches** (PROPOSAL: up to 20 tasks or 10 minutes of waiting, whichever comes first).
2. **Lease first.** The shared T4 lease (`scripts/t4_gpu_lease.py`, same lock file as every other GPU job) is taken before any GPU step and released in `finally`. If the lease is unavailable, the whole batch goes to the frontier. The junior never waits behind training jobs. Training (the Spot T4 window) has priority.
3. **Foreign models are never evicted.** If Ollama reports a resident model that this scheduler did not load, the GPU phase is refused and the batch goes to the frontier.
4. **Admission:** a model is loaded only if `free − footprint (− 1,000 if unmeasured) ≥ 4,300`. Unknown free VRAM (`nvidia-smi` failed) refuses. With these numbers, the 7b needs ≥ 9,783 MiB free, and the judge needs ≥ 12,300 MiB free, i.e. an almost empty GPU.
5. **Phase G (generator):** load the generator once, generate candidates for every task, and verify each candidate with GWAYA on CPU (AST audit, sandbox, judge A). Free VRAM is re-read after the load and after every generation (KV growth). A reading under the floor unloads at once, and the remaining tasks go to the frontier. Then the generator is unloaded.
6. **Phase J (judge):** only if at least one task has a VERIFIED candidate, is routed (JX-H4) to the judge's MET domain, and the judge is calibrated (§5). The judge is loaded once for all eligible tasks and scores only VERIFIED candidates. It gets the same floor checks and is then unloaded. An uncalibrated judge is never loaded, so no GPU time is spent on it.
7. **Backend failures fail closed.** An Ollama crash, or a judge error, is caught; the model is unloaded, the lease is released, and the affected tasks go to the frontier.
8. **Prevention vs detection (limit of this policy).** Admission (rule 4) *prevents* a breach only if the footprints it uses are true **peak** values. The post-load and per-call re-checks (rules 5–6) only *detect* a breach, one step late, and react by unloading. They cannot keep VRAM above 4,300 MiB "at all times" on their own. Two of the tests show exactly this: an under-declared judge, and KV growth during generation. Both make the true free VRAM dip below the floor before the scheduler notices. Hence §9 items 1 and 3 (peak VRAM of the judge and of the generator) are **blocking**: no real run before they are measured and the footprint table is updated with peak values.
9. Only models this scheduler loaded are unloaded (`ollama keep_alive: 0` for the generator, `del model; torch.cuda.empty_cache()` in a separate process for the judge; see §9).

**Why not put one part on the CPU.**
GWAYA's verifier (AST audit, sandbox, judge A's differential check) already runs on CPU, and stays there.
The judge's MET receipt covers NF4 weights through bitsandbytes, which is CUDA-centric.
A CPU judge would be a bf16/fp32 model: about 15 GB of RAM, against about 23.5 GB available (capacity receipt).
It would be a different numeric model from the one evaluated, so it would need its own validation, on inner-val only.
Its speed is unmeasured.
CPU judge placement stays a fallback to measure (§9), not the plan.
A CPU generator is ruled out: the 14b at partial offload already runs at only 2–4.6 tok/s.

## 4. Latency budget (per batch; generator = 7b)

| Step | Number | Source / status |
|---|---|---|
| 7b cold load (first load, disk) | 135.6 s | E16 probe `load_duration`; warm reload 4.3 s |
| Generation + GWAYA loop per task (7b alone, E16 loop + judge A) | 13.3 s wall (11.5 GPU-s) | v3 HumanEval receipt: 2,125 s wall / 1,847 GPU-s for 160 problems; 4.39 GPU-s per call; decode 28.5 tok/s (E16) |
| Judge load (transformers NF4 7B + LoRA) | unmeasured (assume 30–120 s) | **measure** |
| Judge score per candidate (adapter pass only) | ≤ ~0.45 s | **indirect**: held-out scoring ran ~5 min per seed for 346 items × 2 passes (adapter + base) including load (lock → receipt mtimes, 08:27 → 08:32/08:37/08:42). Treat as an upper-bound proxy |
| Unloads | a few s | not measured separately |

A batch of 20 tasks costs about 0.6–4.3 min of loads (warm 7b 4.3 s + judge 30 s, up to cold 7b 135.6 s + judge 120 s), 4.4 min of generation and verification, and about 0.3 min of judging (2 VERIFIED candidates per task).
That is **roughly 5–9 min per batch, ~16–27 s per task amortised**.
The junior is therefore an **asynchronous** worker: Hermes sends it queued work, not interactive turns.
If `qwen3.5:9b` becomes the generator (v3b pending), the per-task time grows: the v3b pre-registration assumes 12–25 tok/s against 28.5, which is unmeasured.

## 5. Decision flow and how the judge is used

```
task ──► JX-H4 route (CPU) ──► generator (GPU phase G): greedy + samples, E16 repair loop
                                  │
                                  ▼
                         GWAYA verify (CPU): AST audit + sandbox visible test + judge A
                         ├─ no VERIFIED candidate ─────────────────────────────► frontier ("gwaya_rejected")
                         ▼
          routed domain ∈ judge's MET domains (today: quantum only)?
          ├─ no  ─► judge ABSTAIN_OUT_OF_DOMAIN ─► frontier (default) | junior answer (owner flag, = arm S behaviour)
          ▼ yes
          judge calibrated on inner-val?
          ├─ no  ─► judge ABSTAIN_UNCALIBRATED ─► frontier
          ▼ yes
          judge scores VERIFIED candidates (GPU phase J)
          ├─ best score < threshold ─► VETO ─► frontier
          └─ else ─► junior answers with the highest-scoring VERIFIED candidate ("RANKED")
```

* **The judge never overrides GWAYA.** It only sees VERIFIED candidates. It can rank them or veto them, never accept a rejected one. A test checks that rejected code is never scored.
* **Score** = `completion_mean_logp` of the candidate given the prompt with the adapter on, `max_len` 512, truncation refused. This is exactly the quantity whose held-out AUROC was MET.
* **Domain.** The DPO v4 adapter is MET on **quantum held-out clusters only** (Qwen/Stim/QuTiP-style tasks). General development tasks are out of its domain, so the judge abstains on them. With the default (`accept_when_judge_out_of_domain = False`), the junior then handles **only quantum-routed tasks**, far below 20 %. To reach the target on general development tasks, the owner must choose one of two options. (a) Turn the flag on: out-of-domain tasks are then accepted on GWAYA alone, which is arm S behaviour, measured 5.3 % false-VERIFIED for the 7b on HumanEval. (b) Wait for a judge that is MET on general code.
* **Abstain threshold:** `calibrate_threshold(..., source="inner_val")`. It takes the smallest threshold whose accepted set reaches the target precision. PROPOSAL: 0.90, with ≥ 48 items, ≥ 12 clusters and ≥ 10 accepted items; otherwise there is no threshold. It refuses any source other than `inner_val`. The data is the adapter's own `val_pairs.jsonl` split: 126 unique items, 16 clusters (`items_sha256 eafd9e0e…`). The held-out receipts (and their `item_scores`) are spent and are never used to tune anything. Computing the scores needs the GPU, so **today the judge is uncalibrated and abstains.**
* **Calibration caveat.** Inner-val pairs are reference code against near-miss mutations, with about 50 % positives. In deployment the judge sees GWAYA-VERIFIED generator outputs, most of which are already correct, so the inner-val precision will not carry over. The real veto and accept rates are known only on arm J's dev split (§8). The inner-val-only rule stays; this is a stated limitation, not a licence to tune on anything else.
* **Serving artefact.** The MET receipt covers exactly this artefact: transformers + PEFT on NF4 `Qwen/Qwen2.5-Coder-7B-Instruct` with these adapter files. Merging the LoRA into a GGUF/Ollama model makes a different model that the receipt does not cover. Using a Qwen 3 base for the judge likewise needs a new DPO run and a new held-out gate.

## 6. Adapter registry entry (done, CPU)

`scripts/register_dpo_v4_adapters.py` wrote a **new** file, `artifacts/experiments/E_JEPAX2_DPO_V4_QUANTUM_ADAPTER_REGISTRY_2026-12-23.json`.
The existing `/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/jepa_x2_adapter_registry.json` was not touched.
The wrapper (`register_dpo_v4_run`) refuses an existing file.
Before writing, it re-seals `final.json`, each seed receipt and each held-out receipt, and checks four things:
* `final.json` is `MET`, real (not a dry run), and names exactly these receipt hashes;
* each held-out receipt passes `decide_verdict` = MET for the base model `Qwen/Qwen2.5-Coder-7B-Instruct`;
* the live adapter hashes equal the receipts;
* after writing, each entry reads back through `load_promotable_adapter`.

`final.json` `receipt_sha256` = `993cebdf2379ee80192d258e771dc9fae57b4eea97f9959ab7b8c41f2b56a768` (verdict MET, margin 0.01).

| Seed | Held-out receipt sha256 | Seed receipt sha256 | `adapter_model.safetensors` sha256 | AUROC adapter / base / length-only (held-out, report only) |
|---|---|---|---|---|
| 1 | `ccdd5f8e…5c9b86` | `e957adea…2f03b` | `b6d4208d…e56aa2` | 0.711 / 0.601 / 0.505 |
| 2 | `ae3144ca…496230` | `7d0da645…58a82237758b66` | `7fcd0551…f10f60` | 0.684 / 0.601 / 0.505 |
| 3 | `b80cc6ec…434287` | `9bb18427…f14` | `8c30dfcd…02e2e8` | 0.724 / 0.601 / 0.505 |

Full hashes are in the registry file and in `final.json`.
**Serving seed: seed 3**, chosen by the rule "highest inner-validation `selected_auroc`, ties to the lowest seed".
Inner val gave 0.683 / 0.686 / 0.766; the held-out numbers were not used for the choice.
The held-out set of DPO v4 quantum is now **spent**: it decided MET and may not select or tune anything else.

## 7. Distillation loop (to pre-register before any run)

1. **Harvest.** Every task escalated to the frontier is logged with its prompt, the frontier answer, GWAYA's verdict on the frontier answer, and the junior's rejected candidates (if any). Only tasks the owner allows for training enter the pool: Hermes traffic may hold private code or secrets, so a secret scrubber runs first and nothing private leaves the host.
2. **Label.** A frontier answer becomes training data only if GWAYA VERIFIES it. Where hidden tests exist, those must pass too.
3. **Data.**
   * SFT: (prompt, verified frontier answer) for the generator.
   * Near-miss DPO pairs: chosen = verified frontier answer, rejected = the junior's GWAYA-rejected candidate on the same task. This is the DPO v4 recipe, and it serves both the generator and a future general-code judge.
4. **Splits.** Cluster-disjoint by task, with the near-duplicate filter of `heldout_adapter_gate`. A **fresh held-out cluster set is frozen (hash committed) before the first training step**; inner-val is drawn from the training side.
5. **Promotion.** Through `evaluate_heldout` → MET receipt → registry → the end-to-end arm (§8). Never by inner-val alone.
6. **Cadence.** Training only in the T4 Spot window (AGENTS.md §2), under the lease. The junior is paused while training runs.
7. **Pre-registration first.** A `docs/E_JUNIOR_DISTILL_*_PREREGISTRATION.md` with frozen recipe, sizes, floors and decision rules, committed before any harvested data is used.

## 8. End-to-end metric and arm mapping

**Primary metric — junior accepted-correct share (JACS)** = tasks the junior answered **and** whose answer is correct (hidden tests, or a later frontier/owner check on a blinded sample), over **all** tasks Hermes sent.

Thresholds (all PROPOSAL, modest):
* **JACS ≥ 20 %** (point estimate), with Wilson 95 % lower bound ≥ 15 %;
* **false-accept rate** of the junior (answered ∧ incorrect, over answered) ≤ **10 %**. This matches the owner's v3b guard; report the Wilson upper bound;
* **no-harm:** the paired correctness of the combined system (junior + frontier) is not lower than frontier-only by more than 1 point (paired bootstrap lower bound ≥ −1 point);
* **cost:** frontier calls saved reported alongside, together with T4 GPU-seconds per task.

These are computed on a fresh task set with a frozen dev/test split, scored once, in the same style as E-X4 §5.

**Which arm of `docs/E_X4_GWAYA_E2E_PREREGISTRATION.md`?** None of R, S, T or U exactly.
* The judge part is closest to **U**: a promoted (MET, hashes verified) adapter used only on routed items. But here the adapter **ranks and vetoes** candidates; it does not generate them.
* The escalation part has no arm: E-X4 states that no arm uses a frontier model. The nearest idea is the unregistered **S2** (§8.2 there: escalate when A rejects), with the frontier in place of the next tier.
* Out of its domain, the junior is **arm S** if the owner turns on `accept_when_judge_out_of_domain`, and **S + escalation** otherwise.
* So this needs a **new pre-registered arm**, "J (junior companion) = T + MET-judge ranking/veto on routed items + frontier escalation", with the thresholds above. It cannot reuse the spent held-out clusters, the same issue that makes U undecidable in E-X4.

## 9. What must be measured on the T4 before any go (owner go required for each)

1. **[BLOCKING] Judge inference peak VRAM**: peak and steady state, at `max_len` 512, adapter on, in a separate process (`nvidia-smi` polling, as in the v3b probe), plus the free VRAM after unload (CUDA context release). This replaces the 7,000 MiB budget.
2. **Judge load time and score latency per candidate**, measured directly, not from mtimes.
3. **[BLOCKING if the 9b is the generator] `qwen3.5:9b` peak footprint** at ctx 4096 / the chosen `num_gpu` (the v3b probe does this), plus its decode speed.
4. **Inner-val calibration**: score the 126 inner-val items with seed 3's adapter, then fit the threshold (§5). Record it in a sealed receipt with the `items_sha256`.
5. **Swap cycle**: generator unload → judge load → judge unload → generator load. Free VRAM must return to ≥ 14,000 MiB each time; this checks that no CUDA context leaks across the time-sharing.
6. **CPU-judge fallback** (optional): RAM and time per candidate of a bf16 CPU scorer, and whether its scores agree with NF4 on inner-val.
7. Real backends for the scheduler's `Backend` protocol: Ollama `/api/ps` + `keep_alive: 0` unload, `t4_gpu_lease.Lease`, `nvidia_free_mib`, GWAYA-Lite `Assistant.solve` + `gwaya_arms.run_judge_a`, `gwaya_arms.Router`, the judge in a subprocess, and Hermes' frontier call. **None of these adapters is written yet.**

## 10. Not done here

* No GPU work, no calibration, no real backend, no Hermes wiring, no distillation pre-registration.
* The GWAYA verifier evidence is limited. The v3 HumanEval receipt's top-level verdict is **NOT_MET**. Only the 7b-alone configuration passed its own limit: 5.3 % false-VERIFIED against 5.5 %. With judge A it kept accepted-correct 0.675, against 0.90 visible-only. v3b (`qwen3.5:9b` gating, guard 10 %) is queued, not run.
* The judge is MET on quantum only; the bio DPO v4 result is separate (see the PR description).

## Owner decision (23 Dec 2026)
"Oui, autorise GWAYA seul hors domaine": outside the judge's MET domain (quantum today), a GWAYA-VERIFIED answer is delivered without the
judge (arm-S behaviour); `accept_when_judge_out_of_domain` now defaults to True. Unchanged: a GWAYA reject always escalates to the
frontier, an uncalibrated in-domain judge escalates, and the VRAM floor and lease rules hold. Expected error level outside the judge's
domain: the GWAYA verifier's own false-VERIFIED rate (7b alone 5.3 % on HumanEval v3; qwen3.5:9b being measured, guard 10 %).


## Owner decisions (23 Dec 2026, afternoon) and what changed

1. **Default generator/verifier of the junior: `qwen3.5:9b`** (think false, `num_gpu` 999, ctx 4096).
   Evidence: GWAYA v3b gating arm PASS, 8 false-VERIFIED out of 107 VERIFIED (7.5 %) under the 10 % guard, fully on the T4,
   25.17 tok/s (`E_GWH12_VERIFIER_V3B_QWEN35_9B_T4.json`). `qwen2.5-coder:7b-instruct` stays the scientific reference
   (6/114 = 5.3 %, v3). `JuniorCompanionT4.generator` now defaults to `qwen3.5:9b`.
   Its footprint is now **measured**: the v3b capacity probe (context-filling generation, `num_gpu` 999) went from 14,912 to a
   minimum of 8,619 MiB free, i.e. **6,293 MiB** (replaces the 7,100 MiB estimate in §2).
2. GWAYA alone is accepted outside the judges' MET domains (already the default, see above).
3. **Judges: DPO v4 MET in quantum and in bio.** The bio adapters are registered in a new file,
   `artifacts/experiments/E_JEPAX2_DPO_V4_BIO_ADAPTER_REGISTRY_2026-12-23.json` (same code as quantum; `final.json`
   receipt `79aece5e…`; every seal and adapter hash re-verified). **Bio serving seed: seed 1**, by the same rule (highest
   inner-val `selected_auroc`: 0.6777 / 0.6772 / 0.6586). Quantum stays seed 3.
   Both adapters are served by **one judge process** (one NF4 base, `load_adapter` + `set_adapter`; one adapter active at a
   time, which is the evaluated "base + this adapter" model). Each domain has its own threshold (`calibrations`).
4. Modest thresholds fixed before the test; honest controls: `docs/E_JUNIOR_COMPANION_FIRST_TEST_PREREGISTRATION.md`.

**Correction to §5 ("max_len 512").** The held-out receipts and the trainer's inner-val scoring both scored with
`completion_mean_logp(..., max_len=max(1024, 512) = 1024, refuse_truncation=True)`. The evaluated scorer therefore takes up to
1024 tokens, never truncating. The judge worker (`scripts/junior_judge_worker.py`) uses exactly that scorer; calibration
scores every inner-val item at 1024 (so `items_sha256` matches the receipts). In serving, a candidate whose prompt + code is over
**512 tokens** (the owner's cap) is refused before scoring and escalates. Scores of anything that fits are identical under both
caps, because nothing is truncated. The T4 measurement probes both 512- and 1024-token inputs.

**§9 status.** Items 1–5 are implemented in `scripts/junior_companion_t4_measure.py` and scheduled (unit `junior-t4-measure`,
logs `/mnt/disks/disk-socrateai-local-1/agora_control/verified_runs/junior_t4_measure/`). Item 7 (real backends) is
`src/hivemind/jepa/junior_companion_backends.py`, with a frontier **stub** that records escalations and calls nothing.
Item 6 (CPU judge) is not done.

## Owner decision (23 Dec 2026, ~16:20 UTC)
"Accepte GWAYA seul pour le bio": if the bio judge stays UNCALIBRATED after inner-validation calibration, bio requests are delivered on GWAYA verification alone (no escalation). `accept_gwaya_alone_when_uncalibrated = {"bio"}`. Quantum keeps the judge rule (uncalibrated quantum escalates); a GWAYA reject always escalates.
