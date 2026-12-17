<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# JEPA-LeanLM NBI-1 Dispatch — First CPU Benchmark on Deduplicated Oncology Lean 4 Theorems (`2026-12-17`)

*Written 2026-12-17 by a language model (Antigravity / Gemini). Not human-checked. Companion to `xaviercallens/HiveMind#1183` (merged `2295a2f5`, JEPA-BioLM B2) and `xaviercallens/SocrateAI-Scientific-Oncology-Epigenetics` NBI-1 (`protocol/JEPA-LEANLM-ONCOLOGY-BENCH-PREREG.md`). Zero file overlap with open PRs `#1159`, `#1180`, `#1190`, `#1191`.*

## Purpose
Executes the first pre-registered, kernel-verified benchmark of **`JEPA-LeanLM`** (`jepa-leanlm:v3` `1.54B Q8_0` and `jepa-leanlm-7b:v3` `7.6B Q4_K_M`) against a deterministic model-free tactic cascade (`baseline_trivial`) on **`41` strictly held-out (`test_ext`)** deduplicated Lean 4 theorems from `SocrateAI-Scientific-Oncology-Epigenetics`.

- **Strictly CPU-only (`0 MiB` GPU VRAM):** forces `CUDA_VISIBLE_DEVICES=""` and Ollama `num_gpu: 0`. Safe to run without stopping or acquiring the Tesla T4 GPU lease.
- **Sealed `tasks_sha256`:** `a6331eff9e1cf535cda9cb5cb60fc908346b6128dee71a6653d880614de6c0c2` (`168` non-`VerdictArithmetic` unique statements: `85 train`, `42 validation`, `41 test_ext`; `21` repeated `TopoStability` v1/v2 statements collapsed onto `lean/TopoStability_v3.lean`; **zero proof bodies exported**).
- **In-file proof splicing:** compiles each candidate inside a copy of its own source `.lean` file (keeping all preceding `import`, `namespace`, `def`, and helper lemmas intact), replacing **only** the locked theorem's proof body and placing `#print axioms <name>` immediately after the theorem inside the open namespace.
- **Positive & negative controls:** compiles the original reference proof of every `test_ext` theorem first (`ref_compiled / 41 >= 0.80` required, else `INCONCLUSIVE`), and verifies 4/4 adversarial rejections (`sorry`, `admit`, `native_decide`, tampered statement).
- **Pre-locked verdict (`L1`):** `PASS` iff all controls pass, `sorry_count == 0`, `axiom_violations == 0`, `b - c >= 5` vs `baseline_trivial`, and exact one-sided McNemar `p < 0.05` (minimum `b = 5, c = 0` gives `p = 0.03125`); otherwise `NOT_MET`.

## What Is Added (0 File Overlap with Open PRs)
- `artifacts/experiments/oncology_leanlm_bench_tasks_168.jsonl` — exact byte-identical copy of `sim/jepa_leanlm_bridge.py --export-tasks --split-seed 20261217` (statement-only, `proof_stripped: true`).
- `scripts/run_jepa_leanlm_oncology_bench.py` — pure-Python CPU-only harness (loopback-only SSRF guard, Tri-Axial static audit, in-file proof splicer, external `lake env lean` / bare `lean` runner, exact McNemar `p`, SHA-256 sealed receipt).
- `artifacts/experiments/CPU_jepa_leanlm_oncology_bench_queue.json` — 4-step CPU queue compatible with `scripts/run_t4_benchmark_queue.py`.
- `tests/test_jepa_leanlm_oncology_bench.py` — fast CPU pytest covering all invariants.

## Running on the GCP Node (or Any Local CPU Machine with Ollama + Lean 4)

```bash
# 1. Preflight (no Ollama or Lean required)
python3 scripts/run_jepa_leanlm_oncology_bench.py --check-only
python3 scripts/run_jepa_leanlm_oncology_bench.py --dry-run --oncology-repo ../SocrateAI-Scientific-Oncology-Epigenetics

# 2. Fast Core-Lean subset (oncodsl, 4 test_ext theorems, zero Mathlib required — descriptive only)
CUDA_VISIBLE_DEVICES="" python3 scripts/run_jepa_leanlm_oncology_bench.py \
  --arm baseline_trivial --split test_ext --only-core-lean \
  --oncology-repo ../SocrateAI-Scientific-Oncology-Epigenetics \
  --out artifacts/experiments/E_JEPA_LEANLM_ONCOLOGY_CORE_BASE_2026-12-17.json

# 3. Full pre-registered 41-task test_ext benchmark (requires a Lake workspace with Mathlib v4.34.1 / v4.34.0-rc2)
#    Start Ollama CPU first via: ./scripts/deploy_jepa_leanlm_local_cpu.sh --profile 7b --no-fastapi
CUDA_VISIBLE_DEVICES="" python3 scripts/run_jepa_leanlm_oncology_bench.py \
  --arm baseline_trivial --split test_ext \
  --oncology-repo ../SocrateAI-Scientific-Oncology-Epigenetics \
  --lean-project-dir <PATH_TO_MATHLIB_LAKE_ENV> \
  --out artifacts/experiments/E_JEPA_LEANLM_ONCOLOGY_BASELINE_2026-12-17.json

CUDA_VISIBLE_DEVICES="" python3 scripts/run_jepa_leanlm_oncology_bench.py \
  --arm jepa-leanlm-7b:v3 --split test_ext \
  --oncology-repo ../SocrateAI-Scientific-Oncology-Epigenetics \
  --lean-project-dir <PATH_TO_MATHLIB_LAKE_ENV> \
  --baseline-receipt artifacts/experiments/E_JEPA_LEANLM_ONCOLOGY_BASELINE_2026-12-17.json \
  --out artifacts/experiments/E_JEPA_LEANLM_ONCOLOGY_7B_2026-12-17.json
```

*(Note: to run the full 4-step queue with a custom Mathlib directory, pass `--lean-project-dir` or run inside a workspace where `lake env lean` resolves Mathlib.)*

## Return Receipt to Oncology Repo
```bash
python3 -I -B sim/jepa_leanlm_bridge.py --ingest-receipt \
  --receipt E_JEPA_LEANLM_ONCOLOGY_7B_2026-12-17.json \
  --hivemind-commit <sha> \
  --out-facts results/jepa_leanlm_oncology_7b_20261217_facts.md
uv run --project aureliadb lia --data-dir aureliadb/data ingest-results --repo .
uv run --project aureliadb lia --data-dir aureliadb/data export-parquet
```
