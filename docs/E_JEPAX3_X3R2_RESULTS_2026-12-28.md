# E17-R / X3R-2: result (28 December 2026)

**Verdict: MET.** A gate-level encoder trained with proved-equivalence pairs and sibling negatives finds the equivalent circuit far more often than any simple counting method, on 822 test classes it never saw. The gain is 69 points over the best simple method; the bar was 3 points.

Plan: `docs/E_JEPAX3_X3R2_GATE_ENCODER_PREREGISTRATION.md` (registered at `cb7ad11b`, with amendment 1). Receipt: `artifacts/experiments/E_JEPAX3_X3R2_2026-12-28.json`, with the earlier steps in `artifacts/experiments/x3r2_2026-12-28/` (preparation, selection, freeze, test claim, one file per training, data generation). The weights are not in the repository; their SHA-256 are in `freeze.json`.

## Numbers

R@1 is the share of queries whose equivalent circuit is ranked first among about 2,100 other renderings of the same core variant. 822 classes of 103 families (1,644 queries), never used before. Arms A, C and J: the mean of three seeds. Intervals resample whole families (10,000 times).

| Method | R@1 on the test split |
|---|---|
| **Arm A: same circuit, written with other gates** | **0.890** (0.860 to 0.917) |
| Best simple method (B5, interacting qubits) | 0.196 (0.166 to 0.227) |
| B6 order of the interactions | 0.139 |
| B7 edit distance of that order | 0.123 |
| Arm J: as A, with the earlier loss (prediction + SIGReg) | 0.190 (0.166 to 0.215) |
| Arm C: partner is a sibling circuit (other class) | 0.077 (0.062 to 0.093) |
| B4 structural counts / B3 language, size, length | 0.014 / 0.007 |
| B1 character n-grams, B2 gate counts (two forms) | 0 |
| Encoder before training (three seeds) | 0 |

| Gate | Needed | Obtained | |
|---|---|---|---|
| Data (before training) | simple methods ≤ 0.30 and B3 ≤ 0.10 on validation; no circuit in two splits; ≥ 600 test classes from ≥ 90 families | 0.092 and 0.003; none; 822 and 103 | pass |
| **P** A − best simple | ≥ 0.03, interval above 0 | **+0.694** (0.657 to 0.730) | pass |
| S A − C | ≥ 0.01, interval above 0 | +0.813 (0.778 to 0.846) | pass |
| K each seed above the best simple | 3 of 3 | +0.693, +0.698, +0.691 | pass |

I recomputed the headline numbers from the per-class scores in the receipt by a separate script: they match.

## What was done

- **Data.** The X3-1 generator, oracle and seed, unchanged. Train: core variants 0 to 5 and 20 to 39 (416 core circuits); validation: 6 and 40 to 43; test: 9 to 16. A validation or test family whose core circuit also exists in train (or, for test, in validation) was dropped: 17 of 128 test families and 9 of 80 validation families. Of the test families that stayed, 103 had a designated pair.
- **Input.** One token per gate (type, qubits, sine and cosine of the angles). The encoder never saw the text, the language or how the circuit was made.
- **Selection** on validation, one seed (11, not counted): plain 0.741, qubits renamed at random 0.832, the larger encoder with renaming 0.825. The renamed 256 × 4 encoder was kept.
- **Training.** Nine counted trainings of 6,000 steps (A, C, J × seeds 1 to 3), about 11 minutes each on the Tesla T4. The selection and the nine trainings ran from 23:04 to 01:38 UTC under the shared GPU lease. The VRAM guard read at least 8,237 MiB free between steps; one `nvidia-smi` reading during the larger selection run showed 6,737 MiB free. The floor is 4,300 MiB. `score` then ran once on CPU (17 minutes) and the test claim file now blocks any second call.
- **Order of events.** The protocol was merged at 22:55 UTC on 27 December. A 30-step smoke run on the GPU came first, on links to the data. Nothing about the test split was looked at before `score`, apart from counts and the designated pairs.

## What is not in the plan

- Amendment 1 (merged afterwards): the protocol said "12 trainings"; the count is 3 selection runs plus 9 counted trainings. The code applied 9.
- The run used the T4 at night, on the owner's word of 27 December.
- After the run I tried, on **validation only**, three baselines that use the rotation angles (the angle multiset, with and without the interactions). They retrieve nothing (R@1 0.000 on 1,255 classes), so the gain is not an angle fingerprint. They were not part of any gate and were not computed on the test split.

## Where it works and where it does not

| Kind, qubits | A | B5 | classes |
|---|---|---|---|
| ghz 3, 4, 5 | 0.95, 0.97, 0.99 | 0.23, 0.29, 0.35 | 56, 64, 64 |
| grover 3, 4, 5 | 0.91, 0.99, 0.94 | 0.07, 0.08, 0.10 | 64, 64, 64 |
| qft 3, 4 | 0.97, 1.00 | 0.32, 0.17 | 56, 62 |
| stabilizer 3, 4, 5 | 0.79, 0.85, 0.88 | 0.20, 0.27, 0.42 | 64, 64, 64 |
| two qubits (ghz, grover, qft, stabilizer) | 0.69, 0.67, 0.57, 0.74 | 0.01, 0.03, 0.03, 0.08 | 16, 56, 16, 48 |

For 80 % of the classes A ranks the partner first in every query; for 5 % it never does.

## What this does not show

- **A tool.** Every circuit has at most 5 qubits, and exact simulation of the unitary answers the question exactly and cheaply: it is how the data were labelled. This tests a learned representation, not a replacement for the oracle.
- **A comparison of methods.** Arm C is trained on purpose to bring non-equivalent circuits together, so A − C says that the equivalence labels matter, not that A beats a competing method. The clearer comparison is with arm J, which has the same input and data and reaches only what counting does (0.19): the loss matters, the input alone does not explain the gain.
- **That no simple method does as well.** The list of seven is finite, and the protocol says so (limit 1). One idea, the angles, was tried afterwards and failed; others may exist.
- **Generality.** Four kinds of core circuit, one generator, rewrites and transpilations of the same source. Nothing is said about real programs, more than 5 qubits, or circuit generation.
- **Independence.** This is one run by the author of the protocol and the code. No second reader has recomputed it. A second reader (another model family) can recompute the statistics from the per-class scores in the receipt, and retrain from the code and the data generator; the weights stay on the machine.

MET promotes nothing to the shipped models. The result is published as it came out; there was no second draw.
