# Pre-registration: LeanLM Run 9, 5 seeds, balanced deduplicated corpus (2026-12-19)

Status: **pre-registered before any run.** Target bar: **70** (owner, trap AUROC ×100), per `docs/MODEL_TARGETS_PROTOCOL.md`.

## Question
Does training on the balanced, deduplicated LeanMaster corpus move the trap AUROC of the Run 8F-style LeanLM recipe to a
gain over the start checkpoint, measured on the same frozen trap set, over 5 seeds?

## Data (frozen)
- Source: `lean4basesource` (LeanMaster), 427,687 files.
- Builder: `build_dedup_corpus.py`. Rules: exclude benchmark mirror paths (ProofNet, miniF2F, mathd/amc/aime/imo);
  drop files with `sorry`, `axiom`, `unsafe`, `native_decide`; drop byte-identical files; drop duplicate normalized statements.
  Result: 1,856,867 records. Receipt `run9_leanmaster_dedup_corpus.jsonl.receipt.json`, SHA-256 `28a1d305fd49ed05…`.
- Balanced sample: per-source cap 15,000, seed 20261219. Result: **119,626 records across 15 sources**. Receipt
  `run9_leanmaster_balanced_v1.jsonl.receipt.json`, SHA-256 `2cf6eaddf93694b4…`.
- Known limits: the largest sources are research repositories (openai-math, xaviercallens-xflt, anthropics); this is a
  domain shift from the mathlib cache used by Runs 5 and 6F. Benchmark exclusion is by path name, not by content match.
  A content-level overlap check against the trap set is required before training (see Gates).

## Arms and seeds
- Start checkpoint: the Run 8F recipe at the same backbone, unchanged. Same trap set, same scoring code.
- Treatment: the same recipe trained on the balanced sample. Steps and learning rate fixed in advance (to be written in the
  run config before launch, and hashed).
- Seeds: 5 (20261219 + 0..4). The trainer must accept `--seed`; today it does not (precondition below).

## Metrics and decision
- Metric: trap AUROC ×100 on the frozen trap set (≥ 12 validation tasks; the trap set is scored once on test).
- Per the protocol: mean over 5 seeds; 95 % interval from 10,000 task-level bootstrap resamples; paired gain over the start checkpoint.
- Decision by `scripts/evaluate_model_target.py`:
  - **MET** if the lower bound of the 95 % interval ≥ 70.
  - **NOT_MET** if the upper bound < 70.
  - **UNCERTAIN** otherwise.
  - **HOLD** if fewer than 5 seeds or 12 tasks.
- If the result is not MET, the bar is **not** changed in this document. A revision to the lower measured bound is written as a
  new row in the revision table, with the measured interval as the reason.

## Gates before any GPU time
1. `--seed` implemented and tested on CPU (not yet done).
2. Overlap check: no trap statement in the balanced sample (normalized-statement hash). Report the count.
3. Config file with steps, lr, layers, batch size hashed and committed.
4. Budget: GPU time capped per seed; no `--auto-release-after`.

## Coordination
- Stop `hivemind-t4-governor` and `hivemind-t4-workgen` only for the GPU window; restart afterwards.
- Notify "Runs HepG2, Jurkat et HiveMind" when the T4 is taken and when it is freed.
- Non-HiveMind GPU users must be checked first (`nvidia-smi`); none were using the T4 compute at the time of writing.
