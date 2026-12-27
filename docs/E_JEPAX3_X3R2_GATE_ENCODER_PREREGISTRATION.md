# JEPA-X³, trial X3R-2: gate-level encoder with sibling negatives (pre-registration)

**Status: registered when this file is merged. Nothing below has been run on the T4, and no score has been computed on the new test split.**
Written on 27 December 2026, after trial X3R-1 (`docs/E_JEPAX3_X3R1_RESULTS_2026-12-27.md`), which stays **NOT_MET**.

Owner's decision, 27 December 2026: the next trial must beat **the best simple method by at least 3 points**. That is gate P in section 5.

## 1. Question

Two circuits can be written with different gates and still do the same thing. Given one circuit, can a trained encoder find its equivalent among about
2,500 others better than simple counting methods can?

**What this trial cannot show.** All circuits have 2 to 5 qubits. For that size, computing the unitary matrix answers the question exactly and cheaply; it is
how the data were labelled. A success would say something about learned representations. It would not give a useful tool for circuits of this size.

## 2. What X3R-1 taught, and what changes

| X3R-1 (R@1 on test: model 0.010, best simple method 0.130) | X3R-2 |
|---|---|
| The encoder read the program text, cut into word pieces | One token per gate: type, qubits, sine and cosine of the angles. The encoder never sees the text, the language or the way the circuit was made |
| The loss had no negatives, but the evaluation is a search among very similar circuits | Each batch holds 16 families × 16 classes. The classes of a family share their core circuit, so each one is a hard negative for the others |
| 96 core circuits in train | 416 core circuits in train |
| 120 test classes from 15 families: standard error of B5 about 0.044 | About 850 test classes from about 110 families: about 0.017 |
| Five simple methods | Seven, with two that use the order of the interactions |

**This is no longer a JEPA loss.** Arm A uses a contrastive loss (InfoNCE). The earlier loss (prediction + SIGReg) is kept as arm J, for the report only, so that
one can see whether the gain comes from the new input or from the new loss.

## 3. Exploration done before this file

All of it used the train and validation splits of X3R-1. No test circuit, old or new, was encoded or scored.

| Tried on validation (120 classes, one core variant) | R@1 |
|---|---|
| B5, the best simple method | 0.173 |
| Other simple variants: order of interactions 0.131, order n-grams 0.106, edit distance 0.108, set of interacting pairs 0.062 | below B5 |
| Gate encoder (1.5 M parameters, seed 1, 1,000 steps), contrastive loss with sibling negatives | 0.238 (0.254 at step 750) |
| The same encoder, contrastive loss with random negatives | 0.192 |
| The same encoder, earlier loss (prediction + SIGReg) | 0.067 |

These figures were looked at several times and come from one seed and 120 classes. They justify the trial and prove nothing. A smaller gain on the test split is likely.

## 4. Design

**Data.** The X3-1 generator, its oracle and its seed are unchanged (`scripts/jepax3_x3r2_data.py`). Splits are made by core variant:

| Split | Core variants | Use |
|---|---|---|
| train | 0–5 (as before), 20–39 (new) | training |
| validation | 6 (from X3R-1), 40–43 (new) | choosing one configuration |
| test | 9–16 (new) | scored once |

Rules carried over from X3R-1: at most 512 tokens; at least two renderings per class; one designated pair per class, with a gate-count cosine of at most 0.5 and
lengths as close as possible. A validation or test family is dropped when its core circuit also exists in train (or, for test, in validation).

The data were generated, and only counts were looked at: of the 128 test families, 17 share a core with train or validation and are dropped (all but four have 2
qubits); of the 80 validation families, 9 are dropped. In variant 6, the families `ghz-2`, `grover-2` and `stabilizer-2` have other classes than in X3R-1, because
the new train cores took some of their circuits. No test score was computed.

**Score.** R@1: the partner must be ranked first. The gallery holds the partner and every rendering of the other classes **of the same core variant**, about 2,500
candidates, as in X3R-1. Each class counts once. Every method goes through the same function.

**Simple methods.** B1 TF-IDF; B2 gate counts (two forms); B4 structural counts; B5 counts of interacting qubits; B6 counts of the merged order of interactions;
B7 edit distance between those orders. The best one **on the test split** is the reference. B3 (language, size, length) has its own bound.

**Arms**, three seeds each, same anchors and same settings:

| Arm | Second circuit of a training pair | Role |
|---|---|---|
| A | the same circuit, written with other gates | tested |
| C | a sibling: same core circuit, other class, written like A's partner | control. If A does not beat C, the encoder only recognises the core |
| J | as A, with the earlier loss | report only |

**Settings.** 6,000 steps, AdamW, learning rate 1e-3 (5e-4 for J), temperature 0.07. The final weights are used, with no choice among checkpoints.

**One choice, on validation only.** Three configurations are trained once with seed 11, which is not counted. The highest validation R@1 is kept; a tie goes to the first.

| Name | Width × layers | Qubits renamed at random, in the same way for a whole family |
|---|---|---|
| `plain` | 256 × 4 | no |
| `relabel` | 256 × 4 | yes |
| `relabel_large` | 384 × 6 | yes |

## 5. Gates and verdict

Differences are paired by class and averaged over the three seeds. The 95 % interval resamples whole families (10,000 times), because the classes of a family are not independent.

| Gate | Condition |
|---|---|
| Data, before any training | On validation, every simple method ≤ 0.30 and B3 ≤ 0.10; no circuit in two splits; at least 600 test classes from at least 90 families |
| **P, primary** | R@1(A) − R@1(best simple method) **≥ 0.03**, and the interval is above 0 |
| S, same circuit | R@1(A) − R@1(C) ≥ 0.01, and the interval is above 0 |
| K, seeds | each seed of A is above the best simple method |

| Verdict | When |
|---|---|
| MET | P, S and K hold |
| NOT_MET | P or S fails |
| INCONCLUSIVE | P and S hold, K fails |
| NOT RUN | the data gate fails |

The result is published whatever the verdict. The test split is opened once (section 7). A MET does not promote anything to the shipped models.

## 6. Order and cost

1. Merge this file. 2. `prepare` (CPU). 3. `select`, then `train`, on the T4 in the day window (07:00–17:00 UTC), under the shared lease, with at least 4,300 MiB
kept free. 4. `score` (CPU).

The cost on the T4 has not been measured: nobody knows yet how long one training takes. The first `select` run gives the figure, and the day windows are used as far as they
go. A finished training is never repeated; if the window closes, the remaining ones wait for the next day. Every step refuses to run if this file, the code or the data have changed since `prepare`.

```bash
python scripts/jepax3_x3r2_data.py --out DATA --earlier X3R1/views.jsonl
python scripts/jepax3_x3r2.py prepare --out RUN --data DATA --tokenizer tokenizer.json
python scripts/jepax3_x3r2.py select  --out RUN --lease gpu_lease.py --until 2026-12-28T16:30:00+00:00
python scripts/jepax3_x3r2.py train   --out RUN --lease gpu_lease.py --until 2026-12-28T16:30:00+00:00
python scripts/jepax3_x3r2.py score   --out RUN
```

## 7. The score step (owner's rules, 27 December 2026)

1. `score` runs **once**, only after the 12 trainings are finished and `freeze.json` lists all of them. A partial freeze is refused.
2. It opens the test split only if the SHA-256 of every weight file and the receipt hash of the freeze are unchanged. Before that, it loads the 12 weight files and runs the
   simple methods on one validation block; if that fails, the test split stays closed.
3. The test claim is a file created exclusively (`test_claim.json`). A second call stops with a message and scores nothing. If the first call fails after the claim, the claim
   stays, `score_error.json` records the error, and nothing is re-run: the owner decides what that run is worth.
4. The result is published whatever the verdict (MET, NOT_MET or INCONCLUSIVE): receipt, per-class scores, a results page. There is **no second draw and no tuning aimed at the
   3-point bar**: no other seed, step count, configuration or data after seeing a test number.
5. If the day window closes before the 12 trainings are finished, the test waits. A training stopped by the window or by the 40-minute lease limit saves its state every 500 steps
   and resumes at the next call; a finished training is never repeated. The test is not opened on an incomplete freeze.

## 8. Known limits

- The designated pairs are chosen to defeat gate counting. A simple method that nobody has thought of could still do better than B1–B7.
- Train and test circuits come from one generator with four kinds of core. Nothing is said about real programs or about more than 5 qubits.
- Arms A and C differ from X3R-1 in input, loss, amount of data and size at the same time. Arm J separates the loss only.
- The interval treats families as independent. Families of one core variant share a gallery, so it may be slightly too narrow.

## 9. Amendments

### Amendment 1 (27 December 2026, written before any selection or counted training had finished): the number of trainings

Sections 6 and 7 speak of "the 12 trainings" and "the 12 weight files". The count the code applies is: **3 selection runs** (seed 11, one per configuration, never counted)
and **9 counted trainings** (arms A, C and J, seeds 1, 2 and 3), 12 in all. `freeze.json` lists the 9 counted ones, and `score` checks the 9 weight files and their hashes.
Wherever section 7 says 12, read 9. The rules of section 7 are unchanged. Nothing else changes: not the data, the gates, the arms, the settings or the code.
