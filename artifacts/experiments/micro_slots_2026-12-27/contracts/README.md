# The six micro-slot contracts, and what became of each

These are the contracts proposed on 26 December 2026 in #1299, #1300, #1301, #1304, #1305 and #1306, copied without any change (they are
sealed by `config_sha256`). The first three carry `status: queued_for_ash_t4_watcher`, which **is out of date**: all six slots were used on 27 December 2026.

No contract is fulfilled as written. The stock `t4-exec` job that each one names was not run. The control center ran its own probes instead, under rules
fixed before each run. The table gives the result of the probes; the limits are in `../README.md` and `../README_slots4-6.md`.

| Contract | What it asks | What was run | Status |
|---|---|---|---|
| Slot 1, GWAYA (#1299) | the 3B → 7B ladder saves at least 10 % GPU time with at most 7.5 % false VERIFIED, **and** `t4-exec --job gwaya` passes | a probe on 20 development items used before | probe passed (15.5 % saved, 0 false of 14); `t4-exec` job not run |
| Slot 2, JEPA-X (#1300) | P0 leakage below 1e-5 through `t4-exec --job jepa_x`, plus RankMe and a word-order diagnostic | a probe that reloads the run-5 adapter | figures reproduced and leakage below 1e-5; RankMe above 20 is also met by the untrained base (84.5), so it says nothing about training; `t4-exec` job not run |
| Slot 3, QuantumLM (#1301) | a real-test score of at least 45 and the P0 leakage below 1e-5 | a probe, 2 of 8 tasks in the time allowed | not decided: score and leakage not evaluated |
| Slot 4, BioLM (#1304) | check of BioLM DPO v4, a 7B model, with RankMe above 20 | a probe of the 1.5B checkpoint of 3 December | the 1.5B adapter does not rank better than its base; **DPO v4 was not measured** |
| Slot 5, co-residency (#1305) | models together on the card in less than 4 GB, 0 % false accepts | a probe of three models on the model server as configured | co-residency not shown; false accepts not decidable in 15 minutes |
| Slot 6, EGM (#1306) | independent verification with `qwen2.5-coder:7b` | a probe with `qwen2.5-coder:7b-instruct` | passed on an easy question only; the pre-registration file named by the job does not exist |

The small test files of the six pull requests are not included: they re-check the seals and a file count, not a result.
