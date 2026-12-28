# E-X4-GWAYA-E2E, amendment 4: the HumanEval test run of S3 aborted on a harness error (28 December 2026)

## What happened
- The MBPP dev run of amendment 3 finished normally (20:56 → 21:43 UTC). Its receipt is unchanged and stays valid: the fix below does not change the config hash.
- The HumanEval test run started at 21:43 UTC and consumed its ledger (`E_X4_GWAYA_E2E_HUMANEVAL_TEST_CONSUMED.json`).
- At 22:05:57 UTC, on problem 47 of 160 (HumanEval/87), it stopped with `GwayaLiteError: only single-line 'assert ...' tests are accepted`. The visible assert of HumanEval/87 spans several lines, and so does the one of HumanEval/1.
- This is a bug in the problem loader I wrote for amendment 3 (its self-check used only 6 problems). It is not a model result. **No receipt was written.**
- The log holds one result line for each of the first 46 problems. **Nobody has read them.**

## Fix
- `one_line()` writes those 2 visible asserts on one line. The AST is checked to be identical, so the meaning does not change.
- `Item.validate()` now runs the assistant's test check on every item **before** the test split is consumed, so an error of this kind can no longer burn a run.
- A test runs all 160 visible asserts through the assistant's check.

## Status
The pre-registered rule says that an aborted test run counts. **The HumanEval test of S3 is therefore consumed, without a verdict.**
A second run needs the owner's explicit word. That run would:
- use a new ledger;
- reuse the same dev receipt;
- record this abort in its receipt;
- run once.

Until then, no S3 verdict exists. Nothing is promoted.
