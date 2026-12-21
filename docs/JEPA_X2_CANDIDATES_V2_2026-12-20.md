# JEPA-X² near-miss candidates v2: more clusters, held-out clean, length-balanced (2026-12-20)

CPU only. No training was done and the GPU was not used. The data is on the local disk at `hivemind_lean4_jepa/candidates_v2/` and is not in git. This PR adds the builder (`scripts/build_jepa_x2_candidates_v2.py`, `scripts/jepa_x2_pinned_io_tasks.py`) and its tests.

## Why

The prompted near-miss DPO runs of 2026-12-20 (#1229) were limited by data. Each domain had 12 clusters, split 9 train / 3 val. In 68–78 % of pairs the chosen code was longer than the rejected code. Those 12 bio and 12 quantum clusters were B2 evaluation tasks: all 12 bio and all 12 quantum clusters appear in `wave2_heldout_candidates/{bio,quantum}.json`. The trainer then removed them from its held-out evaluation.

v2 uses none of the 32 held-out clusters of either domain.

## Result

| domain | clusters (train / val at 0.25) | candidates (valid / invalid) | trainer pairs | chosen longer / equal / shorter | length-only AUROC | length-matched items | before (#1229: clusters / pairs / chosen longer / length AUROC) |
|---|---|---|---|---|---|---|---|
| bio | 42 (32 / 10) | 759 (275 / 484) | 624 | 22.0 % / 43.8 % / 34.3 % | 0.514 | 482 in 39 clusters | 12 / 190 / 77.9 % / 0.546 |
| quantum | 58 (44 / 14) | 1116 (340 / 776) | 909 | 32.5 % / 30.0 % / 37.5 % | 0.519 | 648 in 56 clusters | 12 / 167 / 67.7 % / 0.619 |
| shield | 18 (14 / 4) | 276 (99 / 177) | 232 | 28.9 % / 48.3 % / 22.8 % | 0.523 | 170 in 17 clusters | n/a |

- *Before* is computed from the train and val pairs of the #1229 runs. Its length-only AUROC uses the unique candidates in those pairs.
- The trainer was run with `--dry-run` on CPU on the new files:
  - bio: 42 clusters, 624 pairs, split 32 / 10. 9 B1 `return None` stubs were dropped by the placeholder filter.
  - quantum: 58 clusters, 909 pairs, split 44 / 14.
- *Clusters* means clusters that have both a valid and an invalid candidate.
- *Pairs* are built with the trainer's own function: `build_within_cluster_preference_pairs`, at most 16 per cluster, with the GWAYA Stage-0 filter on.
- *Length-only AUROC* is computed on unique candidates and oriented to its better direction, as the held-out gate does (0.5 means length carries no signal).
- The trainer needs at least 12 validation clusters at `--val-fraction 0.25`, which means at least 48 clusters. Only quantum reaches 48:
  - **bio has 42** and needs `--allow-small-val` or `--val-fraction 0.29`;
  - **shield has 18**.

## Sources

| domain | source | oracle | clusters kept |
|---|---|---|---|
| bio | BioLM B1 tasks (JSON, all splits; not part of the wave-2 held-out set) | exec_harness | 11 |
| bio | HiveMind BioLM B2 oncology, train split | exec_harness | 12 |
| bio | HiveMind BioLM r0, train split | exec_harness | 8 |
| bio | pure functions of the oncology worktree (pinned I/O) | pinned_io_differential | 11 |
| quantum | HiveMind QuantumLM r0, train split | exec_harness | 11 |
| quantum | external quantum catalogue, Amendment-Q1 train split | exec_harness | 32 |
| quantum | external quantum catalogue, wave-3 train builder | exec_harness | 8 |
| quantum | external quantum catalogue, wave-4 train builder | exec_harness | 7 |
| shield | HiveMind SecLM, train split | seclm_asan_poc | 14 |
| shield | HiveMind `src/` security helpers (pinned I/O) | pinned_io_differential | 2 |
| shield | image-protection project metric helpers (pinned I/O) | pinned_io_differential | 2 |

The oracles:
- **exec_harness** runs the task's own test harness in the scientific venv: BioPython / GUDHI for bio, Qiskit 2.6 / Stim 1.16 / QuTiP 5.3 for quantum.
- **seclm_asan_poc** runs the SecLM oracle: gcc with ASan/UBSan, or a Python PoC, plus the static scanner.
- **pinned_io_differential** is new and weaker; see below.

Sources that were searched and not used:
- The CyberNative CVE DPO set: its pairs are preference labels, and no oracle has checked them.
- The image-protection and crypto "shield" projects: no task bank with oracle checks was found there. Only 2 of their metric helpers became pinned-I/O tasks.
- The mined JSONL corpora (`mined_local_project_corpora/`): they have no harness and no wrong code.
- The GCS agora share and the agora inbox: on 2026-12-20 they held results and a skill, with no task data.
- The X3 quantum bank: it is for scoring only.

## Held-out hygiene

The held-out index for each domain has these parts:
- the cluster ids and candidate bodies of `wave2_heldout_candidates/<domain>.json`;
- the bank tasks of every evaluation split. The builder checks that every cluster in the file is one of these tasks.
- For quantum, also:
  - the 48 X3 scoring-only tasks;
  - the external catalogue's own validation, test_ext and OOD tasks.
- For shield: the 8 SecLM test tasks.

A source task is dropped if any of these holds:
- its task id is held out;
- a function it defines has the same name as a held-out function;
- its prompt has char-5-gram Jaccard ≥ 0.70 with a held-out prompt;
- its reference or wrong code has Jaccard ≥ 0.70 with any held-out task code or held-out candidate.

After the build, every emitted row is checked again: its cluster id, its function names, and body Jaccard ≥ 0.85 against the held-out pool. Any hit aborts the build.

Mined tasks get two further checks:
- **Provenance.** A mined bio task is dropped if its source file is the recorded source (`BIO_B2_TASK_META.source_ref`) of a held-out B2 task.
- **Specification.** A mined bio task is dropped if a hand check against the B2 prompts found that its I/O specification equals a held-out one (`SPEC_OVERLAP_EXCLUSIONS`).

These checks dropped three tasks:
- `residualize_linear`, against `biob2_test_ols_residualize`;
- `pool`, against `biob2_val_cell_weighted_pseudobulk`;
- `empirical_p`, against the (1 + k)/(n + 1) p-value in `biob2_val_paired_sign_flip_stat`.

Two near neighbours were kept because their specifications differ:
- `pearson`, which returns NaN on constant input, against Spearman, which returns 0;
- `zrank`, which ranks then standardises, against midranks.

Quantum topic neighbours were also checked and kept, because their specifications differ:
- `q1_qiskit_qft3_exact` builds a circuit, while `qb2_test_qft_matrix` returns a NumPy matrix;
- the generalized amplitude damping task in QuTiP, against amplitude damping in NumPy;
- coherent-state fidelity, against statevector fidelity.

Code-similarity decontamination dropped these tasks:
- bio: `bio_train_protein_mw` and `bio_train_gudhi_betti0`, near copies of `bio_test_gravy_hydropathy` and `bio_test_gudhi_betti1_loop`;
- quantum: `q_train_bell_phi_plus`, `q_train_phi_minus_state` and `q_train_grover_2q_00`, near copies of `q_test_bell_psi_minus` and `q_test_grover_2q_11`.

Earlier runs trained on these five tasks.

Negative controls (`tests/test_jepa_x2_candidates_v2.py`):
- every held-out bio task smuggled into training is detected, under its own id or under a new id with renamed locals;
- a mined task whose file or specification is the source of a held-out task is detected;
- a held-out reference copied into a candidate row of a new cluster is detected;
- a held-out file whose clusters are not bank tasks is refused.

`--audit FILE --domains <d>` runs the same check on any candidate file and exits with status 1 on a leak.

## Controls and labels

- Each task is kept only if, on this machine, its reference passes the oracle and its wrong code fails it. For example, `w4_felis_physical_cat_repetition_check_r2` was dropped because its reference fails.
- Candidates:
  - positives: the reference; an `ast.unparse` reflow; local renames, one with a suffix and one with same-length names; return wrapping. For C: identifier renames.
  - negatives: the wrong code, plus single-edit mutants of *every* positive variant. A mutant of a renamed or wrapped variant has about the same length as that variant, so long positives get long near-misses.
- Every candidate is labelled by running the oracle. Mutants that still pass become positives. Mutants that do not compile are dropped as not near-misses.
- Per cluster, at most 8 positives and 16 negatives are kept. Negatives are picked to match the positives' lengths. The first positive (`::p00`) is the one closest to the negatives' median length, and negatives are ordered by length distance to it.

**Trainer behaviour (unchanged).** `build_within_cluster_preference_pairs` pairs the first positive with up to 16 negatives before it uses a second positive. With 16 negatives per cluster, every pair therefore uses `::p00`. Using more positives would need a trainer change; none was made here.

## Pinned-I/O tasks (new, weaker oracle)

These tasks come from local source trees:
- `jepa_x2_pinned_io_tasks.py` takes top-level pure functions: at most 40 lines, a docstring, parameters with simple annotations, and only allowed imports such as `math`, `numpy`, `re` or `hashlib`.
- It runs each function in the scientific venv on 32 deterministic generated inputs and pins 4–8 distinct outputs.
- The function is kept only if it is deterministic and gives at least 3 distinct outputs.
- The first single-edit mutant that runs but disagrees with the pinned outputs becomes the wrong code.

This checks agreement with the source implementation on a few inputs. It does not check correctness:
- a mutant that agrees on those inputs is labelled valid;
- the prompts come from the first paragraph of the docstring and are less precise than hand-written prompts.

These clusters are tagged `oracle: pinned_io_differential`, so they can be dropped or weighted separately.

## Files (on disk, not in git)

`candidates_v2/` holds:
- `<domain>_train_candidates.jsonl`: rows with `id, task_id, cluster, prompt, code, body, label, passed, kind, family, source, oracle, oracle_stage, language, len_chars, max_heldout_jaccard`;
- `<domain>_tasks.json`: the kept tasks with their harnesses;
- `<domain>_excluded_tasks.json`: every dropped task, with the reason;
- `shield_heldout_candidates.json`: an evaluation file for the 8 SecLM test tasks;
- `manifest.json`: SHA-256 of every file, the thresholds, the source commits and the metrics.

## How to use (not run here)

```bash
python scripts/train_jepa_x2_nearmiss_dpo_t4.py --domain quantum \
  --candidates .../candidates_v2/quantum_train_candidates.jsonl \
  --heldout-candidates .../wave2_heldout_candidates/quantum.json --output-dir ... --dry-run
```

- Every row carries its own prompt, so `fill_prompts` needs no bank lookup.
- The trainer has no `shield` domain: its `--domain` choices and `TASK_BANKS` would need an entry. Its GWAYA filter also takes one language per domain, and shield mixes C (`cpp` in GWAYA) and Python.
- Because none of the 32 wave-2 held-out clusters are trained on, the held-out gate can evaluate on all of them.

## Limits

- One build; the clusters are tasks, not independent samples. Some external quantum tasks are variants of one another, for example several cat-qubit tasks.
- The shorter-than-rejected and equal-length pair rates come from single-token edits. Length is no longer a shortcut, but these pairs teach token-level discrimination only.
- Bio and shield remain below 48 clusters. No bio or shield task was invented to fill the gap.
- The specification check covers only bio; it is a hand comparison of 11 mined functions with 24 B2 prompts.
