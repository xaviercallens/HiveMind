# Large Lean 4 corpus (2026-12-20)

Code: `src/hivemind/jepa/lean4_large_corpus.py`, driver `scripts/lean4_large_corpus_harvest.py`,
tests `tests/test_lean4_large_corpus.py`. Output (never in git):
`/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/lean4_large_corpus_20261220/`
(`manifest.json`, `SHA256SUMS`, `corpus/{train,eval,holdout,dropped}.jsonl`,
`stage_a/raw/*`, `verification/results.jsonl`, `run.log`).

## What it does

1. **Harvest** every top-level `theorem`/`lemma` from 17 disk-2 repositories plus one Mathlib
   snapshot (`d13f23b723`, Apache-2.0, the one built for the v4.34.1 verification env).
   A pair is kept only if its comment-stripped text has no `sorry`, `admit`, `sorryAx`,
   `native_decide`, `ofReduceBool`, `implemented_by`, `p2m_exact_reverting`, and does not name an
   `axiom` declared in the same repository (an axiom declared under a test root such as
   `MathlibTest/` only counts for that root). Files that set `debug.skipKernelTC` are skipped.
2. **Licence per subtree**: the nearest `LICENSE`/`COPYING` walking up from each file. Unknown or
   non-permissive subtrees are skipped and recorded in the per-file status.
3. **Mirror dedup**: a file whose bytes were already seen (e.g. `xaviercallens-xflt` vs
   `anthropics-flt`) is skipped as `mirror_of`; then a global pair dedup on the normalised
   `(statement, proof)`.
4. **Decontamination** against miniF2F (jsonl, `*_v434_verified.json`, `miniF2F-lean4` Lean files)
   and ProofNet (jsonl, ProofNet-lean4 jsonl, `formal/*.lean`, which includes the Putnam part):
   statement normalisation (comments stripped, name replaced by `_`, whitespace collapsed) for
   exact match, plus token 10-gram containment >= 0.6 of a benchmark statement in the pair's
   statement+proof. Drop counts per benchmark go to the manifest.
5. **Splits by file group**, not by record: the group is `family:relpath` (`Thm_X`/`S_X` FLT
   statement/solution files share a group; mirrors share a family). eval 5 %, holdout 5 %.
   An eval/holdout record whose normalised statement already occurs in an earlier split is
   dropped. The run asserts that no file and no statement is in two splits.
6. **Kernel check** (sample, until the deadline): for files whose imports all resolve to `.olean`s
   of a pre-built environment at the *exact* toolchain + Mathlib rev of the source, a temp copy of
   the file with every kept declaration replaced by its extracted `sig := proof` and followed by
   `set_option pp.fullNames true in #print axioms` (so `open Classical` cannot print
   `Classical.choice` as `choice`) is run through `lean --json` with `LEAN_PATH` set to the env (what `lake env`
   sets; `lake` itself is not run, so nothing in the source repos or shared envs is written).
   A pair is **verified** only if its line span has no error and no `sorry` warning and the
   kernel's axiom report is within `{propext, Classical.choice, Quot.sound}`. All other pairs are
   unverified; the manifest gives the verified fraction of the checked pairs per source.
   Before any file, five kernel controls must give the expected verdicts on each env, otherwise
   that env is dropped: a good proof and a proof using `Classical.em` under `open Classical` are
   verified; a wrong proof is an error; a proof through a declared `axiom` and a proof through a
   failed lemma (`sorryAx`) are rejected as non-standard axioms.

## Licence decisions

| source | licence | used |
|---|---|---|
| anthropics-alpoge-rh-original | none stated (README: published without a licence) | **skipped** |
| xaviercallens-mechanica-fluidorum | no licence file | **skipped** |
| atlas-lean | root Apache-2.0, but all Lean is under `v1/`: CC BY-NC 4.0 + no-training rider | **skipped** |
| lean-quantum | MIT | yes |
| all others (13) and Mathlib | Apache-2.0 | yes |

The older pipeline (`lean4_corpus_jepa_pipeline.py`) harvests `atlas-lean/v1` and
`anthropics-alpoge-rh-original`; under these licences those pairs should not be used for training.

## Not on disk / not used

- Lean-Workbook: the HF cache holds only `README.md`.
- PutnamBench: not on disk; "putnam" in the receipts is ProofNet's Putnam section (indexed).
- LeanDojo: code (vendored), not a dataset.

## Running

```bash
systemd-run --user --unit=lean4-large-corpus-20261220 --collect \
  -p CPUAffinity=0-1 -p Nice=10 -p IOSchedulingClass=idle -p MemoryMax=16G \
  -p RuntimeMaxSec=<seconds to 06:45 UTC> -E CUDA_VISIBLE_DEVICES= -E PATH=$HOME/.elan/bin:/usr/bin:/bin \
  <python> scripts/lean4_large_corpus_harvest.py --stage all --deadline 2026-12-21T06:15:00Z
```

Cancel: `systemctl --user stop lean4-large-corpus-20261220`. Re-running the same command resumes:
finished sources (`stage_a/raw/<source>.done.json`) are not re-harvested, the split is skipped
when the stored hashes match, and files already in `verification/results.jsonl` are not re-checked.
The verify stage refuses to start if a split file's sha256 differs from the manifest.

## Run history (2026-12-20)

The first launch (code `1069648d`) printed axioms without `pp.fullNames` and treated
`MathlibTest/` axioms as repo-wide, which rejected almost all Mathlib pairs. It was stopped at
21:50 UTC after 1,050 checked files and relaunched on `4334bdc7`: Mathlib re-harvested, split
re-run, and of the first-run rows only those with no `nonstandard_axioms` verdict were kept
(`v1_rows_accepted` in the manifest; the source declares no axiom that could print like a
standard one), the others re-checked.
At 22:08 it was relaunched on `79d9d302` (competition-problem-id decontamination, split v2:
miniF2F drops 4 -> 43, mostly Mathlib `Archive/Imo` problems in a different formulation), and
after the kernel controls had passed it was relaunched once more with a per-source quota pass
(navierstokes 30, PNT 30, Mathlib 300 files before the openai-math remainder), an
`abnormal_exit` verdict for a `lean` killed by a signal, and an in-script deadline of 06:15.
At 23:26 (`c7c85d55`) the header import parser was fixed: it had stopped at a leading copyright
comment, so files with repo-internal imports looked import-free and were queued (they could only
fail; 243 PNT pairs got `no_axiom_report` that way). At 04:12 (`758110ed`) the summary and the
quota were restricted to files that are eligible under the fixed parser; rows for other files are
reported as `rows_for_ineligible_files_ignored`.

Benchmark self-match control (no Lean): every indexed statement matches itself -- miniF2F
488/488, ProofNet 371/371, ProofNet-lean4 374/374, and 371/371 ProofNet statements after
renaming, doubling the spaces and appending a proof.

## Limits

- Only three sources have a pre-built env at their exact pin (openai-math, openai-navierstokes,
  kontorovich-pnt; plus the Mathlib snapshot). Files that import repo-internal modules need the
  repo built and are not checked; FLT (v4.33.1), physlib, robin1984 etc. have no env tonight.
- The declaration splitter is textual (top-level command at indentation <= the head's); the
  kernel stage is the only authority on whether a pair is a correct proof.
- Peak RSS per `lean` process importing Mathlib is about 6.5 GB; at most 2 workers, and a worker
  is started only when `MemAvailable` >= 7 GB.
