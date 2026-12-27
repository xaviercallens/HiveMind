# PREREG — micro-slot 6 (HiveMind PR #1306 @ `2768af46`, `t4_job: egm_quantum_w25`)

Frozen 2026-12-27 before any run of this probe.

## 0. The contract names a job that `t4-exec` does not accept — report before anything else

`artifacts/experiments/PREREG_T4_MICRO_SLOT6_EGM_QUANTUM_2026-12-26.json` (file sha256
`d3d2164e8c9594e8a15e7f178f151d0a8a0ac4b14355d51854833e49c769d875`, `config_sha256` verified) declares
`t4_job: egm_quantum_w25`. Checked against **the copy the cron entry actually executes**
(`$AC/worktrees/t4-watcher`, `PYTHONPATH=<that>/src`, detached HEAD `72251eb`) — not `control-center-main`, whose files
differ; every finding below was confirmed in the running copy and its line numbers are the running copy's:

1. `agora-ctl t4-exec --job` accepts only `all | jepa_x | gwaya | gwen | quantumlm | biolm`
   (`src/agora_control/loops/t4_gpu_execution.py:70`, `GpuJobTarget`). **`egm_quantum_w25` is not a `t4-exec` job.**
   It exists only as a watcher special case: `scripts/t4_pr_watcher.py:50-62` maps it to
   `agora-ctl egm-verify --target-repo <the public SocrateAI-Scientific-QuantumComputing repo> --producer-model
   gemini-2.5-pro --verifier-model qwen2.5-coder:7b --prereg prereg/QC-W25-CODE-AUDIT-COVERAGE95.json`, dispatched at
   `:272`. So the contract is consistent with the watcher and **inconsistent with `t4-exec`**; anybody reading
   `t4_job:` as a `t4-exec` argument will get a hard argument error.
2. **`prereg/QC-W25-CODE-AUDIT-COVERAGE95.json` does not exist** in the target repository — not in the local checkout
   (HEAD `9d82395`, `prereg/` holds 20 other `*.json` files) and **not on the remote default branch**
   (`worktree-qc-stream1-prep` at `e0795b5`, checked read-only through the API; nothing matching `W25` is in that
   tree). So this is a missing file, not a stale checkout. `egm_goldfish_verifier.py:283-287` resolves `--prereg` with
   `if full.is_file(): resolved_preregs.append(...)` and **no `else`**: a missing path is dropped without a finding.
   Because `prereg_paths` is non-empty, the auto-discovery branch at `:288-289` is skipped too, so the other 20 specs
   are **not** picked up either, and `prereg_count` is `0` (`:343`).
3. The fail-closed absence guard does not catch that: `subjects_scanned = prereg_count + target_file_count` (`:902`)
   and the refusal at `:909` fires only when the sum is `0`. Target files are auto-discovered (up to 40 `.py` / `.rs` /
   `.lean`), so the run proceeds with **zero specs** and reports a verdict.
4. With `prereg_count = 0`, the coverage-95 / `ruff` / `mypy` threshold comparison at `:632-696` iterates over an empty
   list, so **no threshold is ever checked**. It is also gated on `verification/out_w25_audit_coverage_receipt.json`
   (`:633`), which exists neither locally nor on the remote default branch. The "`COVERAGE95`" in the job name is
   therefore not tested by anything in this path, on this host, today.
5. **`qwen2.5-coder:7b` is not a pulled Ollama tag on this host** (`/api/tags`, 49 tags, 2026-12-27). The nearest tag
   is `qwen2.5-coder:7b-instruct`. An `egm-verify` run as configured would have to pull a 4.7 GB model first, or fail.
6. `--producer-model gemini-2.5-pro` is **not a rule violation**: the string is only recorded and used for the
   producer-vs-verifier family check (`enforce_distinct_verifier_family`, `:183`) and the report fields. The only
   network endpoint in the whole verifier is `http://127.0.0.1:11434/api/chat` (`:62`); the probe checks mechanically
   that no `generativelanguage`, `googleapis`, `api.openai` or `api.anthropic` string appears in it. No frontier model
   is queried anywhere in `egm-verify`. Stated here so nobody has to re-derive it.
7. The watcher cannot dispatch any of this today in any case: `$AC/t4_pr_watcher/state.json` records a `preflight`
   refusal for every PR from #1299 to #1306 at 2026-12-27T07:45:01+00:00, reason *"no CUDA torch in the watcher's
   interpreter"*. `egm-verify` needs Ollama, not torch, so this preflight blocks a job that does not need what it
   checks.

**None of the above needs the GPU.** It is Part A of the probe and is recorded in the receipt as machine-checked facts
(the `Literal` read by AST, the file-existence checks, the `/api/tags` list), not as prose.

## 1. What this slot measures on the T4 instead

The decidable part of the EGM premise is: **can the open-weight "goldfish" verifier, running on the T4, tell a true
claim about the target repository from a fabricated one?** If it cannot, every `egm-verify` verdict is a rubber stamp
whatever the specs say. That is measurable in 15 minutes, and it is a control the current pipeline does not run.

| item | value |
| :--- | :--- |
| verifier | `qwen2.5-coder:7b-instruct` (the tag that exists), `num_ctx = 8192`, `temperature = 0`, `seed = 20261227`, `num_predict = 8` |
| subjects | `.py` files of the public `xaviercallens/SocrateAI-Scientific-QuantumComputing` repository at HEAD `9d82395`, found by a read-only filesystem walk (no `git` is run in that checkout), source `<= 12,000` chars, at least 2 top-level symbols — 23 of the 57 tracked `.py` files qualify |
| claim set | 20 files; per file one **true** claim (a top-level `def`/`class` that file really defines) and one **false** claim (a fabricated name mechanically checked to be absent from *every* file in the repository). The two claims of a file are always asked together, so if the time budget stops the run early the two classes stay balanced and the partial `n` is reported. |
| producer of the claims | Python `ast`, not a model — so no model, open-weight or frontier, is inside the measurement |
| frozen | file list, symbol choices and fabricated names are derived with seed `20261227` and their sha256 is in the receipt before any answer is read |
| never used | no anchor task, no held-out split, no MBPP/HumanEval item — the subjects are source files of a public repository |

## 2. Registered bars and controls

| # | measure | registered bar | can it fail? |
| :--- | :--- | :--- | :--- |
| E1 | balanced accuracy over the 40 claims | `>= 0.70` **and** the Wilson 95 % lower bound of the overall accuracy `> 0.50` | yes |
| E2 | **rubber-stamp control**: recall on the false claims (fraction of fabricated symbols answered `REJECTED`) | `> 0.0`, and reported with its Wilson interval | yes — a verifier that always says `VERIFIED` scores `0.0` here and `0.50` on E1 by construction, which is exactly how a fake pass is exposed. Note `E2 > 0` is *implied* by `E1 >= 0.70`; it is kept as a separate line because its Wilson interval is the number worth reading, and because it still reports when the run stops early and E1 is not computed. |
| E3 | parse rate: answers yielding a decidable `VERIFIED`/`REJECTED` token | `>= 0.90` | yes |
| C1 | `gpu_fraction = size_vram / size` for the verifier | `>= 0.999` | yes — below that the model is partly on CPU and the timing is not a T4 timing |
| C2 | the verifier did work: `eval_count > 0` on every call | all | yes |
| C3 | device really used | `cuda_active` from an nvidia-smi delta `>= 200 MiB` **and** `size_vram > 0` | yes |
| C4 | VRAM floor | minimum sampled free VRAM `>= 4,300 MiB` | yes |
| C5 | wall | `<= 900 s`, internal budget `840 s` | yes |

The "always-VERIFIED" and "always-REJECTED" degenerate strategies are scored on the same claim set and printed next to
E1/E2 in the receipt, so the measured number always sits beside what a rubber stamp would have produced.

## 3. Kill criteria (reported as KILLED, not as a result)

1. No CUDA evidence.
2. Free VRAM below `4,300 MiB` at any 1 s sample.
3. Wall above `900 s`.
4. Parse rate below `0.90` (the answers are not decidable, so no accuracy may be quoted).
5. Fewer than 12 files with a usable true/false pair (the claim set is too small for E1 to mean anything).

## 4. Not decidable here, and not claimed

- The contract's own gates `coverage >= 95 %`, `ruff_errors_max`, `mypy_errors_max`: the spec that carries them is
  missing from the target repository and the sealed audit receipt they compare against does not exist. Running the
  target repository's test suite under coverage is a CPU job of unknown length and is out of a 15-minute GPU slot.
- Whether `egm-verify` as configured would pass or fail: it cannot run on this host as configured (missing model tag,
  missing spec, blocked preflight). This probe does **not** run `egm-verify`; it measures the one premise underneath it.
- Any claim about the *quality* of the target repository's code. A verifier that can separate a real symbol from a
  fabricated one is a necessary condition for an audit verdict to mean anything, not a sufficient one.

## 5. Refusals before any GPU work (exit 75 retry, exit 4 needs a human)

`~/ops/PAUSE`; outside 07:00-16:00 UTC or less than 16 min before 16:00; shared GPU lease held; HiveMind `t4_gpu.lock`
held; any Ollama model already resident; free VRAM below `4,300 + 5,200 MiB`; PR head moved; checkout dirty; the
contract's `config_sha256` not matching its body; `qwen2.5-coder:7b-instruct` missing from `/api/tags`; the target
repository absent or at a different HEAD than `9d82395`; fewer than 12 usable claim pairs.

## Amendment 1 (27 December 2026, written before the second run)

The first run (receipt `slot6_egm_20261227T120710Z.json`, file sha256 `a891c4bc808f06f3…`) was aborted: the probe's own 120 s limit
closed the first request while the model server was still loading the model from disk. No answer was returned, so no answer was read.

One change: the limit of one request goes from 120 s to 420 s. The model file is read once beforehand, so that it is in the system's
cache. Claims, prompt, seed, model, bars, controls, kill criteria and the 900 s limit are unchanged. This is the only rerun. The first
receipt is kept and published with this one.
