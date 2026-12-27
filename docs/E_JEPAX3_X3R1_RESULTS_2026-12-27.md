# E17-R / X3R-1: result (27 December 2026)

**Verdict: NOT_MET.** The trained encoder finds the equivalent circuit far less often than a simple count of which qubits interact.

Plan: `docs/E_JEPAX3_X3R_SURFACE_HARD_PREREGISTRATION.md` (registered, not edited). Receipt: `artifacts/experiments/E_JEPAX3_X3R1_2026-12-27.json`.
Scores per class: `artifacts/experiments/x3r1_test_scores_2026-12-27/` (their hashes are in the receipt).

## The question

Two circuits can do the same thing and share almost no gates. Does an encoder trained on pairs that are proved equivalent (arm A') find such a partner better than

- the same encoder trained on pairs that look just as similar but do different things (arm C'), and
- simple surface statistics that need no training?

## Numbers

R@1 is the share of queries whose equivalent circuit is ranked first, averaged over 120 circuit classes never seen in training (240 queries, three seeds per arm).

| Method | R@1 on the test split |
|---|---|
| **Count of interacting qubits (B5, no training)** | **0.130** |
| Arm A' (proved-equivalent pairs) | 0.0097 (95 % interval 0.0014 to 0.0222) |
| Nuisance statistics only (B3) | 0.007 |
| Structural counts (B4) | 0.001 |
| Arm C' (look-alike pairs) | 0 |
| Encoder before training | 0 |
| Character n-grams (B1), gate counts (B2, both forms) | 0 |

| Gate | Needed | Obtained | |
|---|---|---|---|
| G1' A' minus C' | at least +0.01, interval above 0 | +0.0097, interval 0.0014 to 0.0222 | fails, just short |
| **G2' A' minus the best surface statistic** | above 0, interval above 0 | **−0.121**, interval −0.180 to −0.069 | **fails, and decides the verdict** |
| G3 no collapse | RankMe ratio at least 0.4 | 18.4 against 17.1 | holds |
| G4 same sign for the three seeds | all above 0 | +0.017, +0.013, 0 | fails |
| Floor | best arm at least 0.03 | 0.0097 | fails |

The plan says NOT_MET as soon as G2' fails, whatever the floor. The near miss on G1' changes nothing: both arms are near zero, and the plan says that the difference
is not read below the floor.

## What it means

- **At this size and budget, the encoder did not learn the equivalence.** Arm A' scores above zero in 4 of the 120 classes, the count of interacting qubits in 94.
- The task can be solved in part from the text, since that count reaches 0.13 without training. The failure is not an impossible task.
- The encoder did not collapse. The problem is what it represents, not that everything lands on one point.
- **It does not refute the "same world" idea.** The encoder is small (4 layers, 512 wide), trained for 1,500 steps on synthetic circuits of 2 to 5 qubits.

On the easier protocol of X3-2, reported but not gating, R@1 is 0.161 for A', 0.095 for C' and 0.072 for the untrained encoder. That order is the one hoped for, but
counting gates without any training reached 0.68 on that protocol (validation split), which is why this harder one was registered.

## What follows

1. **No new run with other settings to reach a gate.** The plan forbids it.
2. X3-3 (generation) and the link between JEPA-X³ and JEPA-X⁴ required a MET. They stay closed.
3. A new attempt needs a new registration and a reason to expect something else. The clearest one from these numbers: give the encoder the interaction graph of the
   circuit, and require it to beat B5 **with** that graph.

## How it was run

- Tesla T4, 14:12 to 15:40 UTC, code `ef13aebc`, no file changed during the run. Six trainings of 1,500 steps, 82 minutes in total.
- Free GPU memory never went below 7,139 MiB (required: 4,300).
- The checkpoints were chosen on validation and frozen before the test split was opened. Each test item was scored once.
- **Checked afterwards:** seal of the receipt; hashes of the ten score files; means and intervals computed again from the scores per class with separate code (same values;
  the intervals agree to within 0.0004). A second party has not verified it yet.
