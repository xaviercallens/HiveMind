# T4 micro-slots 4 to 6, 27 December 2026: receipts and what they show

Tracking issue: HiveMind #1298. Three probes of at most 15 minutes, run on the Tesla T4 between 11:37 and 12:21 UTC, for the contracts of
#1304 (`79158fd0`), #1305 (`ae64d0b6`) and #1306 (`2768af46`). They are the control center's own probes, not the stock `t4-exec` jobs.
Nothing here has been verified by a second party yet.

| Slot | Result | Lowest free VRAM |
|---|---|---|
| 4, BioLM (#1304) | **fail**: the adapter does not rank better than its own base model. AUROC 0.575 against 0.570 on 156 items, difference +0.005 [-0.027, +0.033]; 0.537 against 0.526 on 88 items, +0.011 [-0.032, +0.080] | 9,749 MiB |
| 5, co-residency (#1305) | **co-residency not shown** (killed by its own rule): each model that is loaded evicts the previous one. The generator's size is confirmed: 6,450 MiB measured, 6,465 in the catalogue; ambient 451 MiB measured, 450 in the catalogue | 8,459 MiB |
| 6, goldfish verifier (#1306), first run | **aborted**, no answer: the probe closed the first request after 120 s, while the model was still loading | 14,807 MiB |
| 6, second run | **pass** on an easy question: 40 of 40 (true names 20 of 20, invented names 20 of 20, Wilson lower bound 0.84 each) | 9,361 MiB |

## Limits

- **Slot 4 is not a result about "BioLM DPO v4"**, which the contract names. That one is a 7B model; micro-slot 3 needed 496 s to load a 7B model in
  NF4, so it needs a slot of 25 to 30 minutes. The model measured here is the 1.5B checkpoint of 3 December. The items are unseen by this adapter,
  but not fresh for the programme. RankMe > 20 is again met by the untrained base (23.7) as well as by the adapter (29.1).
- **Slot 5** ran on a model server set to hold one model at a time (`OLLAMA_MAX_LOADED_MODELS=1`). It does not show that the three models
  cannot fit on the card. It shows that they are not co-resident on this service as configured. "0 % false accepts" cannot be decided in 15 minutes.
- **Slot 6** asks whether a file defines a given name. A text search answers that too, so a pass is necessary for an audit verdict to mean
  something, and far from sufficient. The second run changed only the request limit (120 s to 420 s), written down in an amendment beforehand.

## Defects found in the contract of #1306 (no GPU needed)

1. `prereg/QC-W25-CODE-AUDIT-COVERAGE95.json` does not exist in the target repository. `egm-verify` drops a missing path without a finding and
   then runs with zero specifications, so the 95 % coverage threshold is checked by nothing.
2. `egm_quantum_w25` is not a job of `t4-exec`; only the watcher knows it.
3. The configured verifier `qwen2.5-coder:7b` is not installed on the T4 machine; the probe used `qwen2.5-coder:7b-instruct`.

## Files

`_public.json` files are the original receipts with local paths replaced by `<DATA>`, `<HOME>` and `<PROTECTED>`. Each has a new seal and holds the
original's file SHA-256 and seal under `public_copy`. The `PREREG_*` files are the rules as they were fixed before each run.
