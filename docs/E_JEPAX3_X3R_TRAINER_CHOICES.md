# E17-R / X3R-1 trainer: judgement calls (27 December 2026)

**Result:** the run was made on 27 December 2026 and its verdict is NOT_MET, see `docs/E_JEPAX3_X3R1_RESULTS_2026-12-27.md`. This page was written before the run.

Plan: `docs/E_JEPAX3_X3R_SURFACE_HARD_PREREGISTRATION.md` (SHA-256 `e707f974…`, not edited).
Code: `scripts/jepax3_x3r_trainer.py` (X3R-1), `scripts/jepax3_x3r0_v8.py` (X3R-0). Tests: `tests/test_jepax3_x3r.py`.
X3-1, X3-2 and the registered surface-hard script are imported, not edited.

**Nothing was trained and no GPU was used to write this.** X3R-0 ran on CPU. The end-to-end test run uses made-up circuits, a one-layer
encoder and 4 steps; its receipt is marked `FAKE`.

## X3R-0 result (`artifacts/experiments/E_JEPAX3_X3R0_V8_2026-12-27.json`)

| Check | Result |
|---|---|
| Train and val lines of `views.jsonl` against the X3-1 export | byte-identical (47,834 and 2,934 lines) |
| v8 cores equal to a train or val core | none, so the A4 rule drops no family. The same function finds the known v6/v7 `stabilizer-2` collision |
| G0''' on validation | PASS. All six R@1 and MRR values reproduce the registered ones (best surface B5 0.173, nuisance B3 0.005) |
| Test classes with a designated pair | **120** (floor 96) |
| Ordered train pairs (anchor, true partner) without a C' candidate | 242 of 556,342; no anchor is lost; 0.04 % of draws are redrawn |

No baseline, score or R@1 was computed on test. For test the receipt holds the pair list and the generation and filter counts.

**Provenance.** The data was generated from 13:13 to 13:24 UTC (650 s, 4 processes) by the `generate` function of `jepax3_x3r0_v8.py`,
shortly before that file was first committed; only comments, the first line and lint markers of the file changed in between. The X3-1
generator it calls was the committed file. Versions: Python 3.10.12, qiskit 2.6.3, stim 1.16.0, numpy 2.2.6, scipy 1.15.3, as in the X3-1
receipt. The analysis then ran from commit `65d3d32e`. The trainer changed after that commit (memory guard in the probe, memory freed before the
lease is released), so its hash in the receipt is the earlier one; the functions used by X3R-0 are the same.

## Where the plan could not be followed literally

**The registered script does not run on the v8 data.** Section 6 says to re-run `scripts/jepax3_x3r0_surface_hard.py`. Its `main()` compares
the data with the G0'' receipt of the old views file and exits 3 on any other file. It also writes a profile of the test pairs.
`jepax3_x3r0_v8.py` calls the same functions, unedited, and stores for test only the pair list and the counts.

## Choices

| # | Topic | Choice | Reason |
|---|---|---|---|
| 1 | One stream for both arms | A step draws triples (anchor a, true partner b, wrong-world partner b′) from a generator keyed on (seed, step). A' trains on (a, b), C' on (a, b′) | Shared anchors hold by construction, not by a check |
| 2 | Redraw | A draw without a C' candidate is discarded as a whole; anchor and partner are both drawn again, in both arms | Sections 4 and 7.3 |
| 3 | Checkpoint selection | Highest surface-hard R@1 on validation among the steps at 25, 50, 75 and 100 %; ties go to the later step | X3-2 rule with the new metric |
| 4 | Gallery and unit | All kept test renderings are in the gallery, `qft-5` included (128 classes). The means and the bootstrap use the 120 classes that have a pair | Section 2.1 |
| 5 | Best surface baseline (G2') | Chosen once, on the test point estimates, then fixed during the bootstrap | Section 5 says it is chosen on test; it does not ask to choose it again in each resample |
| 6 | Overlapping verdict rows | Read in this order: G2' fails → NOT_MET; floor fails → INCONCLUSIVE; G1' fails → NOT_MET; G3 or G4 fails → INCONCLUSIVE; else MET | The only order that agrees with every row. A test compares it with the table over all 64 combinations |
| 7 | RankMe (G3) | On all test renderings, mean over seeds | As X3-2 |
| 8 | R@5 | Same gallery and tie rule as R@1. Reported only | The registered function returns R@1 and MRR only |
| 9 | Test scored once | The test split is reachable only through a function that checks the frozen selection and the six checkpoint hashes, then writes a claim file. Each of the 10 test items is saved as soon as it is computed and never computed again | An interrupted scoring can finish under the same freeze. The part records show it if that happens |
| 10 | Step rule (A2) | The 50-step probe runs once, in the first part, with a projection for 6 runs, 3.0 h and a floor of 1,000 steps | Section 6 |
| 11 | Parts | One call takes the lease once for at most 40 minutes and never renews it. A run starts only if it fits in the time left; so does the scoring (9 minutes reserved) | Shared GPU |
| 12 | Same conditions in every part | Hashes of inputs, configuration and code are written in the first part. A later part with any difference stops | A result must come from one version of the code |
| 13 | What is published | Only MET, NOT_MET or INCONCLUSIVE goes to `--receipt`. NOT_RUN, an aborted part or a finished part goes to `status.json` in the run folder | An environment problem is not a result. **To confirm:** section 5 lists NOT RUN as a verdict, so a probe below the step floor would need its status file published by hand |
| 14 | Complete X3-0 receipt | Schema, verdict `BASELINE_RECORDED`, not partial, seeds exactly 1 to 5 | X3-2's check accepted an empty seed list |
| 15 | Plan hash | The plan's SHA-256 is a constant of the trainer. An amendment therefore needs a deliberate code change, and a new X3R-0 receipt | The plan is frozen |
| 16 | G0' and G0'' | Not re-run | They depend on train and val only, which are byte-identical |

## Copied, not imported: the training loop

`train_run` is a copy of the X3-2 function that takes the sampler as an argument; the X3-2 version creates its own. The copy also loads
checkpoints on the CPU. The X3-2 version loads them on the GPU, where restoring the CPU random state should fail; X3-2 was never
resumed, so this was not seen. It was found by reading, not reproduced.

## Not checked

- No line of the CUDA path was executed: mixed precision, allocator cap, memory guard, and resuming on the GPU.
- The peak GPU memory of this encoder was never recorded. X3-2 finished with the same encoder and batch under an allocator cap of 9,995 MiB.
  From the tensors saved for the backward pass on CPU I expect 7.5 to 8 GiB; this is an extrapolation, not a measurement.
  Each part now records the peak and the lowest free memory.
- On an abort, the GPU memory comes back only when the process exits, a few seconds after the lease is released.
