# E-X4-GWAYA-E2E, amendment 1: arm S2 (27 December 2026)

Status: **registered, not run.** Written after the development run of 27 December 2026 and before any run of arm S2. The test split has not been
touched. The original protocol, `docs/E_X4_GWAYA_E2E_PREREGISTRATION.md`, is not changed. It lists S2 as an open choice in section 8, item 2.

## Why

On the 81 development problems the GWAYA judge refused 14 of 66 correct answers. The share it kept is 0.79 (95 % interval 0.69 to 0.88), while the proposed
rule asks for a lower bound of at least 0.80. Ten of the 14 came from the smallest model, and arm S stops there although two larger models have not been tried.

## Definition

**S2 = S, but a refusal by the judge sends the problem to the next larger model.**

1. Arm R runs as before. If the judge confirms its answer, S2 gives the same answer as S.
2. If the judge refuses, the larger models are tried in order with the same settings, seeds and repair rounds as in R. Each answer that passes the visible test
   goes to the same judge, with a second answer from the same model.
3. S2 accepts the first answer that the judge confirms. If there is none, it abstains.
4. If arm R itself found no answer, S2 generates nothing more: all three models have been tried.

The judge, its code hash, the models and the settings are those of the original protocol. S2 uses no hidden test and no larger model than the 7b.

**Known risk.** Each problem sent on is another chance for a wrong answer to be accepted. S2 can therefore have more wrong accepted answers than S.

## Rules (all thresholds are proposals, and the owner may change them before the first test run)

| Question | Rule |
|---|---|
| Does S2 pass? | the four rules of S, against R: at least 100 accepted answers; at most 7.5 % wrong; a smaller wrong rate than R; lower bound of the share kept at least 0.80 |
| Does S2 replace S? | S2 passes, and the 95 % lower bound of its gain in accepted correct answers over S is above 0 |
| Is a test run proposed to the owner after the development run? | only if S2 keeps at least 0.87 of R's number of correct answers, and its wrong rate is below R's |

About 0.87: with some 132 correct answers of R on the test split, a share of 0.86 has a lower bound of about 0.80. The share compares two counts, so S2 can also gain
answers that R got wrong.

If the development run misses the last rule, the result is published, no test run is proposed, and any further change to the judge needs a new amendment.

## Runs

- **Development split:** arms R, S, S2 on the same 81 problems. They have been seen once, so this run chooses, it does not confirm. Expected cost: about 25 to 40 minutes of GPU time (the run of 27 December took 25).
- **Test split:** only on the owner's explicit word, once, with the same `config_sha256` as the development receipt.

Runs without S2 keep their previous `config_sha256`, so the receipt of 27 December stays valid for them. A test checks this.

```bash
python3 scripts/x4_gwaya_e2e_eval.py --split dev --owner-t4-go --arms R,S,S2 --receipt artifacts/experiments/E_X4_GWAYA_E2E_DEV_S2.json
```
