# Lessons learned (LL)

Short, measured lessons from HiveMind operations. Each entry says what happened, the evidence, and the rule we now follow.
Newest first. Add an entry when something costs time, breaks a rule, or misleads a reader.

## LL-2026-12h — Réplication V2 second GPU (`RTX 2070`) de `JEPA-X³ X3R-2` (`RTX-D3` PASS : `A1 = 0,8255` vs `B5 = 0,0929`, `J1 = 0,0207`) & hygiène disque WDDM (28 décembre 2026)

Context: independent V2 verification (`agy-hivemind`, `docs/V2_VERIFICATION_DEC28_RTX2070_D3_X3R2.md`, AMCP `amcp-9ffef3b79c604069`) of `RTX-D3` (`amcp-542588135c974639`, LF SHA-256 `ef7e181c...`, `6/6` script digests verified bit-exact with `origin/main` under Windows CRLF checkout) and live RTX 2070 monitoring (`amcp-88525227204848d0`).

### 1. Second-GPU hardware replication confirms both ingredients of `X3R-2` — high `RankMe` alone (`92,08`) still fails (`2,07 % R@1`)
- What happened: on a completely separate physical GPU/OS (`NVIDIA GeForce RTX 2070`, `8 192 MiB`, Turing `sm_75`, `0 USD/h` GCP, isolated output dir, `test_split_opened: false`, `t4_artifacts_untouched: true`, `select.min_free_mib = 5 778 MiB`), `relabel` won selection (`0,8307`) and seed-1 validation reproduced **`Arm A1 = 0,8255`** vs **`B5 = 0,0929` (`+0,7326 R@1`)**, **`Arm C1 = 0,0195` (`+0,8060`)**, and **`Arm J1 = 0,0207` (`+0,8048`)** — even though `Arm J1` achieved **`RankMe = 92,08`** (higher than `A1`'s `46,06`).
- Rule: never treat high `RankMe` as sufficient proof of semantic invariance; keep sibling-negative contrastive pressure (`Arm A`) paired with structured domain tokens as the baseline recipe for `X3R-3` (`6–12` qubits Clifford + CWE-125 AST, PRs `#1333` + `#1336`).

### 2. Enforce strict disk & WDDM headroom hygiene on 8 GiB Windows workstations
- What happened: during `RTX-D3`, WDDM dipped free VRAM to `1 530 < 1 536 MiB` at `A2` step `4 000/6 000`, triggering a clean fail-closed checkpoint; separately, live telemetry (`amcp-88525227204848d0`) flagged `5,25 GiB` free (`95,6 %` used) on the control drive.
- Rule: delete temporary `.pt`/`.jsonl` scratch files immediately after sealing each JSON receipt, avoid multi-GB model downloads onto nearly full control drives, and pause pinned inference daemons (`Crowd-v1`) if WDDM headroom approaches the `1 536 MiB` floor during multi-seed training.

## LL-2026-12g — Test split `#1334` (`S2 FAIL` 11,5 %, 14/14 erreurs = auto-accord `1.5b/3b`, 0/14 sur `7b`) & Pass 1 RTX 2070 vérifié en V2 (28 décembre 2026)

Context: independent V2 verification (`agy-hivemind`, `docs/V2_VERIFICATION_DEC28_1334_AND_RTX2070_PASS1.md`, AMCP `amcp-f6075357a7cc454c` & `amcp-9e6f478d866b4bf6`) of the single-shot 162-problem test split merged in PR `#1334` (`E_X4_GWAYA_E2E_TEST_S2_2026-12-28.json`, `file_sha256: 4750ffb3...`, `config_sha256: 81397aec...`) and the first live RTX 2070 (`8 GiB sm_75`, `0 USD/h` GCP) receipts (`RTX-D1` `amcp-81e1556efc4143f8`, `RTX-D5` `amcp-096905d4d35b476c`).

### 1. Single-tier self-agreement accounts for `14 / 14` (`100 %`) of `S2`'s test-split errors — `7b` judging had `0 / 14` (`0,0 %`)
- What happened: on the unseen `162`-problem MBPP test split (`#1334`), `S2` halved `R`'s false-VERIFIED rate (`20,8 %` → `11,5 %`, `14 / 122`) and kept `91,5 %` (`108 / 118`, CI95 `[0,841, 0,991]`) of `R`'s correct answers, but **FAILED** the pre-registered `<= 7,5 %` ceiling (`S` also failed at `11,8 %`). Per-tier V2 diagnosis of all `14` surviving errors revealed a stark split: **`11 / 85` (`12,9 %`)** on `1.5b` and **`3 / 23` (`13,0 %`)** on `3b` — every single one (`14 / 14`) accepted via `a_reason = "candidates agree"` (same-tier self-agreement, including both `ok -> wrong` regressions `mbpp-195` and `mbpp-374`) — versus **`0 / 14` (`0,0 %`)** on `7b` (down from `6 / 16 = 37,5 %` in `R`).
- Rule: never let a small tier (`1.5b` or `3b`) self-certify via same-tier agreement; require cross-tier verification (`Arm S3`: `1.5b -> 3b`, `3b -> 7b`, `7b -> 7b`, PR `#1331`). Because the `162`-problem test split is now permanently spent for `R/S/S2`, validate `S3` on `dev` (`81` problems) first and freeze a **fresh unspent holdout pool** before any new single-shot test claim.

### 2. Local RTX 2070 (`8 GiB sm_75`, `0 USD/h` GCP) validated on HiveMind parity (`10/10`) and `E8`/`Leech` FP16 GEMV
- What happened: Pass 1 on the local RTX 2070 (`RTX-D1`, LF SHA256 `8e0f3238...`) passed `10/10` exact HiveMind gateway+shield parity (`qwen2.5-coder:3b`, `reasoning_effort="none"`), recalled a `6 030`-token (`> 4 096`) probe under `OLLAMA_CONTEXT_LENGTH=8192` (`2,45 s`), verified the hash-chained HMT ledger, and stayed at `peak 5 419 MiB` (`min_free 2 588 MiB >= 1 536 MiB`, 72 samples). `RTX-D5` (`10a5d8b6...` / `f4ac67f7...`) measured real `sm_75` FP16 GEMV bandwidth (`361,98 GB/s` Leech-36 `1,50 bpw`, `340,74 GB/s` E8-LUT16 `2,00 bpw`, `3 234 MiB` VRAM) while honestly reporting absent `g++/nvcc` on the Windows host.
- Rule: keep `gateway_fleet_context_tokens` verified against the live Cloud Run fleet (not only local loopback), strip any local hostname notes before committing external receipts into public GitHub, and route `RTX-D2` (`e15_gate.py` Linux `unshare`) through WSL2 or T4 while running `RTX-D1/D3/D4/D5` natively on Windows RTX 2070.

## LL-2026-12f — Percée T4 `X3R-2` (`MET` 0,890 vs 0,196), `Arm S2` dev (`65/81`, 6 faux), fin Boucles 1–2 & diagnostic `Arm S3` (28 décembre 2026)

Context: independent V2 verification (`agy-hivemind`, `docs/V2_VERIFICATION_DEC28_X3R2_AND_S2_2026-12-28.md`) of the 28 Dec Tesla T4 runs merged in PRs `#1327` (`E_JEPAX3_X3R2_2026-12-28.json`), `#1328` (`E_X4_GWAYA_E2E_DEV_S2_2026-12-28.json`), and `#1323` (`producer-num-ctx`), plus completion of Guided Junior Loop 1 (`100/100` PRs merged) and Loop 2 (`39/39` PRs merged).

### 1. Structured representation + hard sibling negatives unlocked `JEPA-X³` (`X3R-1` 0.0097 → `X3R-2` 0.890 `MET`)
- What happened: on `822` unseen test circuit classes (`103` families, `1 644` queries, single test-split open, `min_free_vram_mib = 8 237 MiB`), switching from raw program text (`X3R-1`: `0.0097`) to gate-level tokens (`type, qubits, sin/cos(angle)`) with sibling-circuit contrastive negatives (`Arm A`) reached **`R@1 = 0.890`** (`[0.860, 0.917]`) against **`0.196`** for the best simple baseline (`B5`), a **`+69.4 pt`** gain (`3/3` seeds `+0.693 / +0.698 / +0.691`). Crucially, `Arm J` (exact same gate-level input, earlier prediction + SIGReg loss) reached only **`0.190`** (`[0.166, 0.215]`), and `Arm C` (sibling-partner control) reached `0.077`.
- Rule: **both** structured domain tokens (AST / gate / graph) **and** hard family-level negatives are required for semantic-equivalence retrieval; neither input structure alone (`Arm J = 0.190`) nor raw text (`X3R-1 = 0.0097`) suffices. Keep the scope honest: `X3R-2` covers synthetic `<= 5`-qubit circuits where exact simulation labels the oracle; `MET` promotes nothing to shipped models and motivates `X3R-3` (scaling beyond 5 qubits / transferring structured graph + sibling-negative InfoNCE to real code/Lean/Security domains).

### 2. `E-X4-GWAYA-E2E` Arm `S2` recovers 98.5% of `R`'s correct answers — remaining 6 wrong answers come from single-tier self-agreement
- What happened: on the `81` MBPP dev problems (test split `162` untouched), escalating on judge refusal (`S2`) recovered **`65/81` correct** (`0.985` of `R`'s `66`, clearing the `>= 0.87` dev→test proposal bar) while reducing wrong accepted answers from `8/74` (`10.8%`) to **`6/71` (`8.5%`)** with **`0` new wrong answers** (`mbpp-186` and `mbpp-510` rescued). However, `8.5%` stays `1 pt` above the amendment's `<= 7.5%` test pass bar. Inspecting all `6` surviving wrong rows (`mbpp-121, 179, 217, 219, 22, 60`) showed every single one ended with `a_reason = "candidates agree"` — and **`4/6`** were accepted by **`1.5b` or `3b` agreeing with itself**.
- Rule: single-tier self-consistency cannot break correlated small-model blind spots. Test **cross-tier differential verification (`Arm S3`)** (larger tier `3b`/`7b` verifies `1.5b`/`3b` on generated differential inputs before accepting, escalating on disagreement) on `dev` before deciding whether to open the one-shot `162`-problem test split.

### 3. Record under-load `min_free_vram_mib` inside every GPU evaluation receipt
- What happened: `#1320` and `#1328` enforced the `4 300 MiB` floor live via `Runner._guard()` but saved only `free_vram_before_mib` and `free_vram_after_mib` (`14 909 MiB`) in the receipt JSON, leaving peak load telemetry outside the sealed artifact.
- Rule: every GPU harness must persist the minimum probed free VRAM observed *during* model load/inference (`min_free_vram_mib`) directly inside the sealed JSON receipt.

## LL-2026-12e — Audit des pistes JEPA-DNA, SADL, INTACT, 360°-JEPA & discipline d'enchaînement JEPA-X² → X³/X⁴ (26 décembre 2026)

Context: review of December 2026 external JEPA discussions (`SADL` `arXiv:2611.21596`, `INTACT` `arXiv:2607.26056`, `INTACT-Zero` demo, `360°-JEPA` `arXiv:2612.22573`) and cross-project oncology feedback on `JEPA-DNA` (`arXiv:2602.17162v4`). Pre-registered for the ~29 Dec GPU window in `docs/E_JEPAX_SADL_INTACT_DEC29_PREREGISTRATION.md` + `artifacts/experiments/PREREG_E_JEPAX_SADL_INTACT_2026-12-29.json` and tracked in `JEPAXatacaleplan.md` §12 (`0 MiB` GPU used; `ROADMAP.md` untouched).

### 1. Re-verify the failure mode in our own receipts before importing a fix (`E17 X3-2` vs `JEPA-DNA`)
- What happened: cross-session feedback attributed `E17_good_views = NOT_MET` primarily to `RankMe` collapse and suggested VICReg + cosine diversity loss + SGDM for both `E17` and `Rust B`. Re-reading `artifacts/experiments/E_JEPAX3_GOODVIEWS_X3_2_2026-12-22.json` showed `G3 (RankMe)` **passed** (`16.77` / `19.82`), `G1` passed (`+0.115`), and `G4` passed (`3/3` seeds); only **`G2 (A - C surface-matched = -0.002)`** failed — with an encoder that had **`"no projector, no predictor"`** and **`AdamW`**. Also, `JEPA-DNA` Table 4 shows `1.92x–3.98x` training VRAM overhead (inference `1.00x`), and its cosine loss (§3.3.2) is `L_jepa`, not a separate cosine diversity term.
- Rule: isolate `JEPA-DNA` upgrades one factor per arm in `E17-v2` (4-layer Transformer predictor + latent re-masking + 2-stage `freeze_encoder_steps` protecting `ker(V_0)`; `SGDM 0.9` vs `AdamW` on the EMA/JEPA branch only, decoupled from DPO; deterministic `VICReg` vs pre-norm `LeJEPA/SIGReg` × `SADL`), keep the surface-matched `Arm C` and gate-count baseline on the same split (`LL-2026-12c §1`), and guard T4 VRAM (`>= 4,300 MiB` free).

### 2. Separate reproducible papers from viral video demos (`SADL`/`INTACT`/`360°-JEPA` vs `INTACT-Zero`)
- What happened: community threads conflated `SADL` (code + checkpoints, MIT), `INTACT` (code + 72 checkpoints, MIT), `360°-JEPA` (distinct team, panoramic encoder fix), and `INTACT-Zero` (23 Dec video demo only: no paper, no training code, no weights, no failure statistics, no OOD protocol).
- Rule: register only reproducible methods with honest caveats (`SADL` small-batch/LayerNorm still untested; `INTACT` must sit behind our non-clamping CBF shield as `Guarded-A-CBF`); lock `INTACT-Zero` as `EXCLUDED / UNVERIFIED_DEMO` until reproducible code, weights, and full evaluation protocols exist.

### 3. Strict owner phase order: finish JEPA-X² + GWAYA real T4 validation before X³/X⁴ prototyping
- Rule: keep the current GPU T4 focus 100% on finishing real-condition validation of **JEPA-X²**, **GWAYA**, and the operational loops. Only after that closes (around ~29 Dec, daytime `07:00–16:00 UTC`, owner go required) run the pre-registered **JEPA-X³ / JEPA-X⁴** prototyping and verification tracks step by step.

## LL-2026-12d — Length-neutral DPO v4, GWAYA v3b, Lean/Rust A and first junior companion runs (23–24 December 2026)

Context: completion of the 3-day stabilization window. Receipts: PRs `#1259`, `#1260`, `#1262`, `#1263`, `#1265`, `#1266`, `#1267`, `#1269`, and `#1270` (independently V2-verified by `agy`); summary `docs/BILAN_CONNAISSANCES_2026-12-24.md` and `docs/LEAN_RUST_JUNIOR_RESULTS_2026-12-24.md`.

### 1. Fixing the data confound unlocks genuine DPO lift (Quantum, Bio, Lean B MET)
- What happened: after length-neutral `candidates_v3` removed the length shortcut (`length-only = 0.505`), DPO v4 passed all 3 seeds in Quantum (`0.684–0.724` vs `0.601` base) and Bio (`0.740–0.746` vs `0.572` base), and Lean Part B passed (`0.592–0.595` vs `0.568`, `length-only = 0.500`, though E1 top-10% false accepts were `31.6% > 20%`).
- Rule: never chase hyperparameter sweeps when a shortcut baseline beats the model; rebuild the dataset to be shortcut-neutral first, and keep `lean4` uncalibrated/fail-closed until calibrated below the 20% E1 bar.

### 2. Generation truncation (`num_predict=512`) caused Quantum Run 1 to FAIL — and the judge's 512-token serving cap still masks judge scoring
- What happened: in Quantum Run 1 (`FAIL`, `13/40` JACS, `2/15 = 13.3%` false-accept), `91/155` calls hit the 512-token generation cap. Raising `num_predict` to `2048` (Amendment 4) yielded **Bio `PASS` (`26/40 = 65%`, `0` wrong)** and **Quantum Run 2 `PASS` (`14/40 = 35%`, `0` WRONG)** with `min_free_mib >= 7,351 MiB`. However, all `3` judge vetoes in Bio and all `3` in Quantum Run 2 hit the judge's **512-token serving cap (`too_long`)**, so **zero vetoes came from the judge score itself**.
- Rule: always log `length_stops` and `judge_refusals` separately from score-based vetoes. Do not credit the judge score for a PASS driven by GWAYA + truncation; raise and recalibrate the judge cap (`~1024` tokens) on `inner_val` only before claiming judge lift.

### 3. Cold-load timeouts and `exec()`/`exec_module` shortcuts must be avoided structurally
- What happened: `rust_seed` failed on the first Ollama cold-load call at `120 s` (fixed to `900 s` in `#1267`), skipping `rust_label`/`rust_b`. Separately, PR `#1262` tripped `SEC-01` for `exec()` calls in test helpers; replacing `exec()` with in-process `exec_module` is still an unacceptable workaround for running generated/reference code.
- Rule: always size first-call Ollama timeouts for cold model loads, and always execute generated or reference code in an isolated subprocess (`scripts/junior_ref_subprocess.py`), never via `exec()`, `eval()`, or `importlib` `exec_module`.

### 4. Multi-session discipline (`Producer != Verifier`, owner-only merges)
- Rule (`AgoraSwarmHermes #42`, `docs/REMOTE_SESSIONS.md`): Claude Code keeps priority on its branches, `agy` works on `agora/agy/<topic>` as independent V2 verifier (quoting `file_sha256` + `receipt_sha256` seals), and **only the owner merges PRs** (never force-push).

## LL-2026-12c — JEPA-X³ X3-2, DPO v3, GWAYA v2, E7b-1 and the run incidents of 20–22 December 2026

Context: three days of pre-registered T4 runs while HiveMind was frozen (owner's autonomy mandate). Receipts: PRs #1242, #1244, #1250,
#1253; summary `docs/BILAN_CONNAISSANCES_2026-12-22.md`, `docs/E17_X3_RESULTS_AND_QWEN_T4_2026-12-22.md`.

### 1. A control arm that matches the surface is what decides; X3-2 is NOT_MET

| Gate | Rule | Result |
|---|---|---|
| G1: good views vs bad views | gain of at least +0.10 | **pass**: +0.115 [0.088; 0.141] |
| G2: good views vs surface-matched pairs | gain of at least +0.05 | **fail**: −0.002 [−0.022; 0.018] |
| G3 (no collapse), G4 (same sign on 3 seeds) | — | pass |

- What happened: oracle-verified views beat bad views clearly, but pairs that only share surface statistics did exactly as well. The
  trained encoder (test R@1 0.173) is also far below a gate-counting baseline (0.680 on validation, different split).
- Rule: always include a surface-matched control arm and compare with the surface baselines **on the same split**. A gain over a weak
  control (bad views) is not evidence for the mechanism. G2 fails any threshold above 0, so this is not a matter of a strict bar.

### 2. Thresholds: modest, fixed before, never relabelled
- What happened: the owner judged the pre-registered bars (+0.10, +0.05; 7.5 % / 5.5 % false-VERIFIED) too strict for open-weight models:
  4–5 % false-VERIFIED is already good, and the gain should be judged on the whole system.
- Rule: new pre-registrations use small margins (CI lower bound > 0, or a few points), keep every control (length-only, surface
  baselines, held-out clusters, CIs), and never change a verdict already issued.

### 3. Length explained most of the first DPO "success" (JEPA-X²)
- What happened: +0.14 to +0.23 AUROC on 20 Dec became +0.05 to +0.10 at equal length (v2, then v3 with an 8-config sweep). In Quantum the
  held-out set has a length confound opposite to the training data (length-only 0.629 "longer is valid" vs 0.534 "shorter is valid").
  The selected configs scored 0.81 / 0.73 on a small inner validation (20 and 35 positives) and 0.56 / 0.58 on new clusters.
- Rule: a length-only (and length-matched) baseline in every gate; fix the data, not the recipe; size the inner validation before a sweep.

### 4. The verifier, not the learned judge, carries the gain today (GWAYA)
- What happened: differential testing gives 4–5 % false-VERIFIED with 3B/7B (14–18 % with the visible test alone). The confirmation is
  INCONCLUSIVE only because the 1.5b tier had 99 VERIFIED for a floor of 100.
- Rule: compute the power and the floor before registering; drop tiers that add little (1.5b: +4 VERIFIED for +16 % GPU).

### 5. Report the robust part of a mixed result (E7b-1)
- What happened: NOT_MET (looped model worse and 2.5× slower than an untied model of the same memory), but terminal KV sharing cut the
  KV cache 3× at no perplexity cost, for both looped arms.
- Rule: a "positive signals" section next to the official verdict, with its caveats; never as a replacement for the verdict.

### 6. Orchestration incidents: each cost GPU time, none changed a verdict
| Incident | Cause | Fix |
|---|---|---|
| X3-0 start failed after 2 min | `ensure_local_drive_caches()` points `HF_HOME` into the frozen checkout; offline mode found an empty dataset cache | `HF_DATASETS_CACHE` in the launcher |
| X3-2 launched during X3-0 | orchestrator accepted the per-seed **partial** receipt (any valid JSON) | #1252: complete receipt only |
| X3-2 crashed at start | `--device cuda` has no index; `set_per_process_memory_fraction` rejects it | relaunched with `cuda:0`; #1254 |
| E7b-1 resume failed on GPU | RNG state reloaded on the wrong device | #1244 |
| E7b-2 timeout nearly too tight | 12 h for ≈ 11.4 h of measured training | raised from measured step times |
| F45 projection 2× optimistic | dry-run timing on an idle CPU, run on a shared one | measure under the real load |
- Rule: replay the loading phase of a frozen checkout off-GPU before a long run; a precondition check must test **completeness**, not
  parseability; tests must not use `{}` as a valid receipt; set timeouts from measured step times with ≥ 25 % margin; on a Spot VM keep
  hourly checkpoints, a boot-time resume unit and the keepalive scheduler.

## LL-2026-12b — Looped models audit (Part I & II, `arXiv:2610.23036` / `arXiv:2610.06833`) & codebase reality check (20 December 2026)

Context: evaluated *Towards Looped Models Done Right* (Benhao Huang et al., IFM / USC / CMU) for GWAYA (`#20`), HiveMind (`#66` / `E7b`), and JEPA-X²–X⁴ while the improvement loop is paused.

### 1. Audit summary multipliers before putting them on a roadmap

- What happened: a first synthesis treated `~75%` fewer MoE parameters, `~3×` smaller KV cache, `1.79×` faster prefill, `~2×` faster RL gradients, and `95%` stability at loop 8 as uniform wins. Checking the papers showed that only the first two match Part I/II under specific training conditions (learned entropy-regularized depth prior + `OrthoInj`; fixed-depth breaks KV sharing, dropping 1.6B GSM8K `50.6% → 21.2%`). The `1.79×` prefill student loses `1.0–4.5` downstream points and costs 25% teacher pretraining tokens; `2×` RL is scoring+backward only (not end-to-end) and unverified on `Qwen2.5-Coder-1.5B`; `95%` at loop 8 is not a universal guarantee; prelude injection helps code (`HumanEval+ +5.49`) but hurts math (`MATH500 -3.60`, `GSM8K -2.51`).
- Rule: classify every imported paper figure into *aligned-to-reproduce* vs *unverified/trade-off* inside the pre-registration before writing any code.

### 2. Inspect existing implementations before assuming a benchmark measures the real thing

- What happened: `LoopedExpertBackbone` already exists in `src/hivemind/core/btm_upcycle.py`, and `HiveMindSpec.lean` already had Theorem 91. Inspection showed `LoopedExpertBackbone` runs **without a KV cache**, `evaluate_terminal_kv_sharing` is only a penultimate-vs-terminal cosine proxy, and Theorem 91 was a `Nat` subtraction inequality (`residual - contraction < residual`).
- Rule: distinguish real serving measurements from proxy metrics (G0 requires a real cached decode path before E7b runs), and distinguish arithmetic sanity bounds from algebraic/metric theorems in Lean 4 (and remember Lean cannot prove that gradient-trained weights satisfy `L < 1` on real activations).

### 3. Never compound two unverified hypotheses in one experiment

- What happened: a combined test coupling looped fixed-point halting with JEPA-X³ good views (`E17`) was considered. Neither `E17` nor `E7b` has been run yet.
- Rule: run `E17` (non-looped good views) and `E7b` (looped fixed-point + real terminal KV) independently first; `JEPA-X⁴` convergence starts only if both are `MET`.


## LL-2026-12 — JEPA-X reading of an external paper, and a paused loop (18–19 December 2026)

Context: the owner asked for an analysis of Balestriero & LeCun (arXiv:2610.39302) as a lever for JEPA-X², then a JEPA-X³ plan.

### 1. Quote the audited figure, not the published one

- What happened: the first analysis took QuantumLM 51.41 and SecLM 81.80 as the "lagging domains". The repository had already corrected both on 13 to 14 Dec: 15 of the 51.41 points are file-presence checks, and 81.80 is Pass@8 6/8 on n = 8.
- Evidence: `docs/roadmap/JEPA_X_MULTI_DOMAIN_ROADMAP_2026.md` §0b. The owner's request to "review the figures" caught it.
- Rule: before building a plan on a score, grep the repository for its audit line and use the corrected value with its N and CI. A lag that comes from the instrument is fixed by the instrument first.

### 2. Separate the headline comparison from the controlled one

- What happened: the paper's headline is a 109M encoder beating a 72B model. The controlled result is the same encoder and texts under three objectives (0.184, 0.111, 0.088). The 42x is in samples, 14x in tokens.
- Rule: when importing a result, quote the matched-control number, state the unit (samples or tokens), and never repeat a headline ratio as a HiveMind claim.

### 3. Negatives are not the lever; check what actually moved

- What happened: in Run 4 the AUROC gain (0.638 to 0.70) came from 1,000 steps and hybrid pooling; the trap negatives added +0.006. Good views change the positives, which Run 4 did not test.
- Rule: every new objective gets a step-matched and token-matched control, plus a surface-matched control, so a gain is not credited to the idea when the budget explains it (arm C in E17).

### 4. A theorem is not a transfer result

- What happened: the platonic result assumes a finite world, injective renderings and a spectral gap, shown on text and images. We have about 100 to 130 verified candidates per domain bank.
- Rule: write the limits (view independence, synthetic domain, finite-sample regime, alignment is not generation) in the pre-registration before the run, and add a spectral-gap gate that can stop the run with no training.

### 5. Pause means pause

- What happened: on "stop the loop" we left PRs 1201 and 1202 unmerged and started no VM, and did only analysis and documents.
- Rule: while the loop is paused, produce documents and pre-registrations only; merges, GPU runs and new code PRs wait for an explicit restart.


## LL-2026-11 — CrowdGPT × HiveMind weekend (14–15 November 2026)

Context: a joint training weekend with CrowdGPT (Vxtzq) on the dense 1 B model Crowd-v1. HiveMind offered its Tesla T4
(GCP Spot), its gateway (`hivemind/crowd-v1` served) and its volunteers. Release v3.4.2 carries the fixes below.

### 1. GPU memory: a "budget" is not a cap, and pausing does not free memory

- **What happened.** The T4 must keep at least 4,300 MiB free for inference (AGENTS.md). Running CrowdGPT's client next to
  `llama-server` (4.8 GB, always on) and a producer that loads ~3.6–3.9 GB on demand broke that floor four times:
  - 16:02 UTC: 1,061 MiB free. A paused client still held ~4.9 GB when the producer loaded a model.
  - 17:15 UTC: 3,421 MiB free. At round start the server-assigned fp32 cohort used ~4 GB despite `--vram-gb 1`, and the
    finished round's 948 MB upload was lost when the watchdog stopped the client.
  - 10:38 UTC (MoE sweep): 3,925 and 4,061 MiB free, in two runs.
- **What worked.** A watchdog that reads free memory every 5 s and stops (not pauses) the client after 5 s below the floor.
  No inference service was OOM-killed.
- **Rules.**
  - Treat any client's memory flag as a hint. Only a measured free-memory watchdog, or a hard per-process cap
    (`torch.cuda.set_per_process_memory_fraction`) in our own workers, protects the floor.
  - A paused process keeps its VRAM: when memory is short, **stop** the process, then relaunch with backoff.
  - Do not co-train on a GPU that also serves on-demand model loads. Parked as `PARK_T4_COTRAINING_WITH_INFERENCE`
    (`docs/roadmap/PARKED.md`, receipt `artifacts/experiments/CROWDGPT_T4_COTRAIN_2026-11-14.json`).
  - Before a breach, budget it: `free − inference peak − 4,300 MiB` must exceed the trainer's measured peak.

### 2. Ask the model's author before changing its architecture

- **What happened.** We prepared an 8-expert Sparse-MoE upcycle of Crowd-v1. Its author said Crowd-v1 is dense and should
  not be split. Our runs also showed no benefit: 1 of 7 rounds accepted, for a 0.0012 eval-loss gain.
- **Rule.** For a partner's model, confirm the architecture plan with its author first, then measure on real data before
  announcing it. Parked as `PARK_CROWD_V1_MOE_UPCYCLE`.

### 3. Public pages and agent-readable JSON drift away from the truth

- **What happened.** On the weekend, the live `/raid` page promised "500 HMT welcome grants" while the gateway's starter
  grant was 0 (and `/signup` said 0.00 HMT). It still offered the stopped MoE split and its command. The public
  `/v1/hivemind/community/v34-outreach` JSON, read by agents, did the same.
- **Rules.** Render amounts from the live configuration (`starter_grant_hmt`), never from hard-coded text. When a plan is
  stopped, update every page and JSON that announces it the same day, and add a test that the stopped claim is gone.
  Fixed in PR #917.

### 4. "Measured" must mean measured

- **What happened.** Three receipts overstated or mislabelled reality:
  - the egress receipt called modeled numbers (payload size × assumed cadence) "measured" (PR #918);
  - the accounts receipt was all zeros because it ran where no database exists (PR #919);
  - on the real database, "88 accounts / 64 active nodes" were 8 accounts active in 7 days and about 3 machines. Endpoint
    rows multiply behind rotating tunnels, and seeded accounts look like users (PR #919).
- **Rules.** Every receipt row states its basis (`measured`, `modeled`, `client_log_reported`). Count machines by hardware
  class and accounts by evidence of use (requests, password, heartbeat). Quote these numbers in posts and the paper.

### 5. Documentation can promise a safety check the code does not run

- **What happened.** The OpenTrainer orchestrator's docstring promised Multi-Krum, but the round close averaged every
  accepted delta, so one learner under the L2 cap could steer the model (PR #923). The delta L2 cap also had three values
  (25, 50, 100); it is being unified at 25 (PR #924).
- **Rule.** Each safety promise in a docstring or doc needs a test that fails without it (for example, a planted poisoned
  delta must be excluded).

### 6. A decision to stop must be enforced, not only announced

- **What happened.** Three minutes after the owner's decision to stop T4 contributions, the launcher was run again by an
  unknown caller (no SSH session, no cron; probably another agent session). That run submitted one more round.
- **Rules.** Encode stop decisions in a file the launcher refuses on (`crowdgpt_client/T4_CONTRIBUTIONS_STOPPED`, exit 3).
  Agent sessions sharing a machine announce what they start and stop, claim shared work before doing it, and match other
  processes by command line **and** working directory.

### 7. Getting volunteers: the link and the first step matter more than the post

- **What happened.** Reddit brought about three quarters of identified referrals; each post's traffic was mostly gone within
  a week. About 1,000 unique clones in 14 days produced no outside comment, issue or PR. Links pasted with a trailing ")"
  or "]" returned 404 on `/signup`.
- **Rules.** Put each URL on its own line. The gateway now redirects these typos (PR #917). Lead with a three-command
  start, state the cost honestly (no rewards, ~0.9 GB upload per round, ~1.5 GB/hour), and follow up in the same
  thread rather than relying on one post. The join page now lists each role's upload budget (PR #918).

### 8. Cost: check that scheduled machines really stop

- **What happened.** The T4 VM rebooted at 22:18 Paris on 14 November, just after its 22:00 schedule stop, and ran idle all
  night.
- **Rule.** After a scheduled stop, confirm the instance state; a schedule does not stop an instance that something
  restarted. Monthly target: 150 USD.

### 10. Other projects' jobs share the GPU (night of 15–16 November)

- **What happened.** An owner-authorized expert (MoE) night run had a hard memory cap of 5,091 MiB and stayed at
  ≥ 5,161 MiB free for 250 rounds. At 03:02 Paris free VRAM fell to **365 MiB**. The cause was a cron job from another of
  the owner's projects on the same VM (`0 2 * * * AutoevolveAI/scripts/run_cron_dream.sh`): it loads an 842 MB model and
  trains a LoRA on the T4, peaking at about 6.6 GB. Next to llama-server alone it would leave about 3.5 GB free, below the
  floor. The watchdog stopped the HiveMind worker; inference survived.
- **Rules.** Before a night run, list every GPU job on the machine (`crontab -l`, systemd timers, other agent sessions),
  not only HiveMind's. Every GPU job on the T4, from any project, must check free VRAM against the floor before it
  starts.

### 11. Write results as you go, and compare with the starting point

- **What happened.** That night's worker printed its report only at the end, so the stop lost every round's result
  (fixed: `<work_dir>/rounds.jsonl`, PR #926). Reconstructing from checkpoints, I first said no round changed the model
  because all 250 checkpoints were identical. That was wrong. Compared with the **starting** state, round 1 had changed
  it, reproducing byte for byte the one accepted round of 14 November.
- **Rules.** Flush one result line per round. When judging whether training did anything, compare against the start
  state (or a rejected run), not only consecutive checkpoints.

### 12. Small bugs in the data path cost more than bad hyper-parameters (16 November)

- **What happened.** The expert (MoE) training was stuck for two runs. The cause wasn't the learning rate but three
  quiet bugs:
  - every round trained on the same first `steps × 64` tokens (the window never moved with the round);
  - the evaluation measured only the first of 7 experts;
  - "more data" was never read, because of a 600-row cap per source.
- **What changed once fixed (PR #926).** Held-out loss over all 7 experts fell from 5.385 to 5.271 (−2.12 %), with 26 of
  75 rounds accepted. Before, only 1 round in ~257 had been accepted, always to the same state.
- **Rules.**
  - Log what each round actually trained on (`data_offsets`) and check that it moves.
  - Make the evaluation cover every part of the model you claim to improve.
  - When adding data, check how many tokens the run actually consumed. Here it was ~154 k of 1.66 M available.

### 13. One bad step must not end a run; a recipe does not transfer by default

- **What happened.** Round 50 raised `router_logits must be finite` (fp16 on a T4, where bf16 isn't available) and ended
  a 49-round run. Separately, the JEPA study's recipe (lr 2e-5, taken from a paper on fully trained models) left
  Crowd-v1, an early checkpoint, at 0 % exact match: the answer loss went 8.17 → ~3.0, and the predictions start right
  but never stop.
- **Rules.**
  - A non-finite step rejects that round, restores the model and moves past the data window (PR #926). Only other
    errors stop a run.
  - Before a pre-registered comparison on a new model, check that the baseline can clear the floor. Calibrate the
    learning rate on the baseline arm only, by training loss, never by test accuracy.
  - If a frozen study turns out uninformative, don't re-score it: pre-register a separate follow-up before seeing more
    data (E-STP-1b, committed before any E-STP-2 result).

### 14. Read the failing step, not the first log you are shown

- **What happened.** For PR #927, `gh run view --log-failed` showed the Lean audit step. I called the failure flaky and
  re-ran it. It failed again. The job API showed the failing step was the test suite: 1 real failure in 6,005
  (`test_no_lateral_movement`: the new `--train` mode fetches data from `datasets-server.huggingface.co`).
- **Rules.**
  - Use `gh api …/actions/runs/<id>/jobs` to find the failed **step**, then read that job's full log.
  - Don't re-run CI before the failure is understood.
  - A safety test that flags new egress is a policy question for the owner. Don't hide the URL from the scanner.

### 18. A zero router is a tie, and ties are broken differently on CPU and GPU (25 November)

- **What happened.**
  - The MoE upcycle initialises every router to zeros.
  - The correction candidate `e50_r00` kept the router at that start (λ_router = 0). Campaign E-MOE-C3 then froze it
    there in two arms.
  - Zero logits tie all 8 experts. torch's top-2 picked experts (6, 5) on CPU, where every judge run happened, and
    (0, 1) on CUDA, where the T4 trained.
  - The frozen-router arms therefore trained experts the judge never used: their logits equal `e50_r00`'s to 0.0.
  - `e50_r00` itself turned out to be "base + two fixed adapters", not a routed mixture, and only on CPU.
- **Evidence.**
  - `artifacts/experiments/E_MOE_C3_tiebreak_analysis_2026-11-25.json`: after the frozen-router arms, only
    `expert_0` and `expert_1` changed.
  - CPU top-k gives (6, 5) at every size and thread count tested.
- **Rules.**
  - Before any router experiment, break the symmetry: a small random router init, or a deterministic tie-break.
  - Treat any candidate with a zero router (reset or frozen) as device-dependent. Serve it only on the device class it
    was judged on, and say so.
  - When an arm scores *exactly* like its reference (difference 0.0, CI [0, 0]), suspect the instrument before reading
    it as "no effect".
  - Check which experts a router actually selects before describing an add-on as a mixture of experts.

### 15. A red `main` makes every PR red; a CI re-run tests the old merge (17 November)

- **What happened.** After #937 made criterion E1 pass, nobody regenerated `docs/MVP_SCORECARD.md`. The scorecard
  test then failed on `main` and on every open PR (#927, #935). Re-running #935's failed job failed again, because a
  re-run tests the merge commit built at the first run, against the old `main`.
- **Rules.**
  - When every open PR fails the same test, check `main` first: fix it there once (PR #939), then update each
    branch.
  - After `main` changes, use `gh pr update-branch <n>` (or merge `main` in). A plain re-run won't pick up the fix.
  - Any PR that changes an MVP receipt runs `python scripts/mvp_scorecard.py --write` in the same PR.
  - Dependabot PRs touching workflows or protected dependency files are blocked by the owner-only gate
    (OWN-01/CB-04) on purpose. Leave them to the owner.

### 16. Re-measure a stop rule after you change what a round does (18 November)

- **What happened.** The IP-293 brief asked to stop a MoE run after 3 rejected rounds by default. It was written
  when a rejected round replayed the same tokens and could never succeed. After the data-cursor fix, every round
  reads new data, and rejected streaks often end in an improvement: in run `104052Z`, 3 of 23 accepted rounds came
  after 3 or more rejections, and the longest streak before an acceptance was 6. On 18 November, round 8 (a new best)
  came right after 4 rejections. A default of 3 would have stopped run 2 near round 19 and lost 12 of its 23
  accepted improvements.
- **Rules.**
  - Set stop thresholds from measured streak lengths of the current recipe, with headroom (default 8 suggested to
    PR #941).
  - When a brief's premise is fixed by a later PR, update the brief, so contributors don't implement the old
    assumption.

### 17. Check which data a run actually reads, not only how much (18 November)

- **What happened.** Each learner's MoE shard lays its experts' data out one after another, and the data cursor
  reads it in order. For three days, about 262 k tokens per learner, learner 0 trained only on general web text and
  learner 1 only on code. Maths and physics data were first read at run 4 round 107; the all-expert eval then fell
  5.19 → 5.09 in five rounds. Two evaluations that day (#944 at the row start, then mid-row) had already shown the
  pattern: code −22 %, maths and exoplanets slightly worse.
- **Rules.**
  - A run's receipt must say which experts' tokens were read so far: the manifest now records `shard_layout` and
    `expert_first_offset` (PR #946).
  - Prefer `--interleave-block-tokens 1024` for new MoE campaigns. Don't change the layout in the middle of a
    campaign, because data offsets would change meaning.
  - When a loss falls suddenly, check the data cursor before you credit the recipe.
  - Evaluate a model on content as well as format. Scoring from the start of a row mostly measures the template;
    score mid-row too.

### 18. Compute the prose null-space projector `P_0` on pre-LoRA hidden activations and strip shared `EOS` tokens from JEPA views (29–30 November)

- **What happened.** In the initial Lean 4 JEPA-LLM (`HiveLean-2026`) run on the Tesla T4, `general_prose_drift_nats`
  was non-zero and `RankMe` isotropy failed because (a) `P_0` was computed on post-`out_proj` activations instead of the
  exact pre-LoRA input space `model.forward_pre_lora(prose_inp)`, and (b) every `view_a` (`theorem_signature`) and
  `view_b` (`proof_term`) sequence ended with the same `EOS_ID` token, collapsing `_last_real_state` along a shared
  direction.
- **Evidence.**
  - Removing the trailing `EOS_ID` from view sequences, centering batch latents (`center=True`), and projecting
    `model.lora_A.copy_(model.lora_A @ P_0)` on pre-LoRA hidden states achieved `annihilation_norm = 0.0` (`< 1e-6`),
    exact `0.0000` nats drift on `D0_general_prose` across all 14 Tesla T4 stages (`4,177` → `47,963` pairs), and
    `normalized_rankme = 0.503–0.576` (`isotropy_passed = true` on 14/14 stages).
- **Rules.**
  - Always build `V_prose, P_0` in the exact vector space multiplied by `lora_A` (`forward_pre_lora`) with rank
    `<= d_model / 2`.
  - Never terminate paired JEPA views (`view_a`, `view_b`) with an identical padding/EOS token when pooling the last
    active token state.
  - Interleave multi-corpus training records deterministically before mini-batch slicing so early steps do not train on
    a single repository and trigger per-domain `RankMe` ratio rejections in the `JEPA-WSP` critic.

### 19. Bound directory walks and offload all Lean 4 `.olean`/`.ltar` caches to Disk 2 (29–30 November)

- **What happened.** Disk 1 (`/`) had only `25–27 GB` free (`83%` used), while Disk 2 (`/mnt/disks/disk-socrateai-local-1`)
  had `1.2 TB` free and held `367,193` `.lean` files across 15 repositories (including `anthropics-flt` with `60,478`
  files, `openai-math` with `122,141` files, and `anthropics-alpoge-rh-original` with `175,187` files). Calling
  unbounded `sorted(repo_root.rglob("*.lean"))` on a `175k`-file tree stalls on directory traversal before reading a
  single declaration.
- **Rules.**
  - Bound recursive `.lean` discovery with `itertools.islice(repo_root.rglob("*.lean"), max(500, max_pairs * 6))`
    and support Lean 4.34+ `module` / `public theorem` / `@[simp]` prefixes in declaration regexes.
  - Force `TMPDIR`, `HF_HOME`, `TORCH_HOME`, `XDG_CACHE_HOME`, `UV_CACHE_DIR`, `CARGO_TARGET_DIR`, `LAKE_CACHE_DIR`,
    and `HIVEMIND_LEAN4_OLEAN_OVERLAY_DIR` onto Disk 2 (`configure_disk2_cache_offload`) so Disk 1 loses `0 B`.
  - Use header-vs-body splitting (`split_lean4_header_and_body`, `kimina-lean-server` / `lean4-repl` `env: 0` reuse),
    zero-copy symlinked `.olean` overlays (`prepare_symlinked_olean_chunk_overlay`, `l1lean.py` pattern), and
    out-of-`mmap` `lean4export` + `nanoda_lib` comparator checks (`audit_comparator_and_nanoda_safety`).

### 9. Tooling notes for agents

- In worktree-isolated sessions, compound shell commands that touch git are refused: run plain, separate commands.
- `rm -rf` is refused; delete files by name and `rmdir` the folder.
- The PR security scanner reads any roadmap ID of the form `HM-S…`/`HM-M…`, or "fixes #N", in a PR's title or body
  as a claim (CB-02). A docs-only PR that cites one is blocked, so describe such PRs without those IDs.
- A check that failed and later passed on the same commit stays in `statusCheckRollup`. Judge each check by its
  latest run.
- `docs/roadmap/planetary_streams.json` keeps one entry per line: edit it as text. `json.dump` rewrites ~700 lines.
- Restoring the gateway database for counts: `litestream restore` into a private scratch folder, read aggregates only,
  delete the copy at once.

## Weekend numbers (T4, 14 November 2026)

| | Value |
|---|---|
| CrowdGPT rounds submitted by the T4 | 5 (895–949 MB each, ~36 min apart) |
| Floor breaches stopped by the watchdog | 2 during CrowdGPT runs, 2 during the MoE sweep |
| MoE upcycle rounds accepted | 1 of 7 (−0.0012 eval loss) |
| Outside contributors who posted for help | 0 |
| T4 contributions stopped | 2026-11-14 19:31 UTC (owner decision); all T4 training stopped 2026-11-15 ~19:45 Paris |

## Overnight numbers (T4 & Disk 2 Lean 4 JEPA-LLM, 29–30 November 2026)

| | Value |
|---|---|
| Lean 4 repositories indexed on Disk 2 (`/mnt/disks/disk-socrateai-local-1`) | 15 repos (`367,193` `.lean` files, including Anthropic FLT, Alpöge & Anthropic RH/GRH, OpenAI Navier-Stokes/Euler/TenProofs/PrimeGaps, Kontorovich PNT+, Robin1984) |
| Decontaminated zero-`sorry` `(signature, proof)` pairs harvested (Waves 1–70) | `127,076` (`train = 88,290`, `eval = 26,026`, `holdout = 12,760`, `is_disjoint = true`) |
| Leased Tesla T4 GPU JEPA-LLM stages completed (Stages 1–14) | 14 stages (`4,177` → `47,963` pairs; `peak_vram_mib = 111.6–114.7 MiB`, `free_vram_after_mib >= 9,600–14,616 MiB`) |
| General prose drift (`D0_general_prose` via `(s*B)(A @ P_0)`) | `0.0000` nats across all 14 stages (`annihilation_norm = 0.0 < 1e-6`) |
| `Mid-row > Full` NLL gain advantage (`J_pairs` / `J_stp` vs `A` / `S`) | `+0.15` to `+0.24` nats on 14/14 stages (`normalized_rankme = 0.503–0.576`) |
| Disk 1 (`/`) storage consumed by the 12-hour campaign | `0 B` (100% offloaded to Disk 2 `hivemind_lean4_jepa/`) |

