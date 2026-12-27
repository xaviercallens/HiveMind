# T4 micro-slots 1 to 3, 27 December 2026: receipts and what they show

Tracking issue: HiveMind #1298. Three probes of at most 15 minutes, run on the Tesla T4 between 08:37 and 09:19 UTC, for the
contracts of #1299 (`c42d3982`), #1300 (`122a8e47`) and #1301 (`aaf2f7ca`). They are the control center's own probes, not the
stock `t4-exec` jobs, which train a 64-dimensional toy. Nothing here has been verified by a second party yet.

| Slot | Result | GPU evidence | Lowest free VRAM |
|---|---|---|---|
| 1, GWAYA cascade (#1299) | registered checks **pass**: 0 false VERIFIED out of 14, 15.5 % fewer GPU seconds with the 3B → 7B ladder than with 1.5B → 3B → 7B (185.9 s against 219.9 s), same coverage (14/20) | Ollama reports the three models fully on the GPU; nvidia-smi peak 5,050 MiB above baseline | 9,859 MiB |
| 2, JEPA-X (#1300) | the run-5 figures are **reproduced**; P0 leakage below 1e-5; the RankMe gate **does not discriminate** | torch peak allocated 3,180 MiB on `cuda:0` | 11,303 MiB |
| 3, QuantumLM (#1301) | **partial**: 2 of 8 tasks in the time allowed, both solved at turn 1 | torch peak allocated 5,638 MiB on `cuda:0` | 8,999 MiB |

## Limits

- **Slot 1** uses 20 MBPP development items already used in the v1 confirmation. It is a sanity and cost check, not a new
  confirmation. With 14 VERIFIED answers, the guard would also have passed with one false VERIFIED. There is no
  `peak_cuda_allocated_mib` field, because the models run inside Ollama and not inside our process.
- **Slot 2**: RankMe > 20 is met by the trained adapter (110.3) **and by the untrained base model** (84.5), evaluator formula. A gate
  that the base model passes says nothing about training. On `tactic_reverse`, AUROC is 0.569 for the adapter against 0.484 for
  the base, with 33 traps and an interval of about ±0.14: not decidable.
- **Slot 3**: loading the model took 496 s of the 687 s, so 6 of 8 tasks were not run. The target of 45 was not evaluated. The P0
  leakage was not measured. The length-only control is neutral (0.502 on train, 0.504 on inner validation), which was already known.

## Files

The `_public.json` files are the original receipts with local paths replaced by `<DATA>`, `<HOME>` and `<PROTECTED>`. Each has a new seal and
holds the original's file SHA-256 and seal under `public_copy`. Seal: SHA-256 of the JSON without `receipt_sha256`, with
`sort_keys=True, separators=(",", ":")`.
