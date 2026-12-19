# Model targets: protocol and status (JEPA-X / LeanLM / SecLM / BioLM / Rust / PhysLM)

Status: **proposal, 2026-12-19**. Targets are the owner's numbers; this file fixes how they are measured and decided.
No target is validated yet. Quantified decisions come from `scripts/evaluate_model_target.py`.

## Rules (apply to every target)

1. **Measure the same tasks the baseline was measured on.** Test tasks are frozen and hashed before any run.
2. **Five seeds, same task list.** The reported value is the mean over seeds.
3. **Uncertainty over tasks.** 95 % interval from 10,000 task-level bootstrap resamples (fixed seed 20261219).
4. **Paired gain.** Where a baseline exists, the gain over the starting checkpoint must have a lower 95 % bound above 0.
5. **Decision uses the lower bound.** MET only if the lower bound reaches the bar. NOT_MET if the upper bound is below it. Otherwise UNCERTAIN.
6. **Minimum size.** At least 5 seeds and 12 tasks. Below that the status is HOLD and no claim is made.
7. **Selection on validation only.** The test set is scored once.
8. **Receipts.** Each result carries a SHA-256 of its input and output. Results go in a results PR, never in a model card.
9. **No publication.** Nothing is pushed to Hugging Face, Zenodo or Ollama under this protocol.

## Targets and current status

| Model | Bar (owner) | Best measured number | Source of the number | Status |
|---|---|---|---|---|
| LeanLM (trap AUROC ×100) | 70 | 71.5 (Run 5, 2,000 steps) | single run, no CI, drift +0.0047 at the limit | UNCERTAIN until 5 seeds + CI |
| SecLM (CVE clean split, ×100) | 90 | 92.26 | 145 clean pairs, generation guard regressed (2/8 → 1/8) | not accepted: CI too wide and generation guard fails |
| BioLM B1 | 80 | 78.30 | B1 run | NOT_MET (gap 1.7, no CI) |
| BioLM B2 | 85 | 85.73 | **equals the starting checkpoint; no iteration beat it** | NOT_MET as a training gain |
| Rust (RustLM) | 80 | base 75.4, RustLM 73.3 | R0 honest AUROC / generation not verified | NOT_MET; generation check **HOLD** |
| PhysLM | 85 | 87.16 | few tasks | HOLD until ≥ 24 tasks and CI |

Reading the table: no target is validated today. Two numbers (LeanLM, PhysLM) are above their bar but are single measurements without a confidence interval. SecLM's number is above its bar on a sample too small to decide. BioLM B2's "85.73" is the start checkpoint, not a training result, so it must not be cited as a gain.

## How to reproduce a row

```
python scripts/evaluate_model_target.py SPEC.json
```
`SPEC.json` holds `bar`, `scores` (seeds × tasks) and optionally `baseline` (same shape). The output gives the mean, the 95 % interval, the paired delta with its interval, the status and the receipt. Tests: `pytest tests/test_evaluate_model_target.py`.

## Bar revisions (kept with the original bar, never silently overwritten)

| Date | Model | Original bar | New bar | Reason | Owner |
|---|---|---|---|---|---|
| 2026-12-19 | Rust (RustLM) | 80 | 75 | Measured base is 75.4 and RustLM 73.3: an 80 bar was out of reach of the current recipe. 75 is only meaningful as a **paired gain over the base** (RustLM minus base must have a lower bound above 0), not as an absolute number the base already reaches. | yes |
| 2026-12-20 | LeanLM (Run 8 40-trap set, paired) | 70 absolute (Run 5 trap-v3 set) | paired gain ≥ +0.02 on the Run 8 40-trap set, lower 95 % bound > 0 | Run 5's 0.715 was measured on the trap-v3 set, not the Run 8 set. A single seed of Run 9 gives 0.642 against a base of 0.548 on the same set, so 70 cannot be compared with it. A small, paired and honest gain is the realistic bar for this recipe. | yes (owner request) |

## Open items

- Freeze and hash the test task lists for each model before the next run.
- Re-run LeanLM and PhysLM with 5 seeds and report the intervals.
- Decide, per model, whether the owner's bar stays or is moved to the measured CI lower bound of the current best.
