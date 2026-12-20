# AutoResearch-Verify: CPU Analysis & Claude Code T4 Handoff Brief (2026-12-20)

Status:
- **CPU work (`JX-H4` screen + `GW-H1/GW-H2` E16 receipt analysis + hostile AST guard)**: **COMPLETE** (`0 MiB` VRAM, `0 USD` GCP).
- **Live Tesla T4 runs (`GW-H1/GW-H2 --mode t4-live`, `E17`, `E7b`)**: **AWAITING OWNER "GO"** (enforced fail-closed by `--owner-t4-go` and `AGENTS.md` `>= 4,300 MiB` free VRAM floor).

## 1. Campaign `JX-H4` (CPU-Only, Compact Calibrated 11-Specialist Router)

Receipt: `artifacts/experiments/E_AUTORESEARCH_JXH4_CPU_SCREEN_2026-12-20.json`
Append-only log: `artifacts/experiments/results_jx_h4_cpu.tsv`
Contract / Mutable file / Judge:
- `scripts/autoresearch_verify/jx_h4/program.md`
- `scripts/autoresearch_verify/jx_h4/routing_policy.py` (single mutable file)
- `scripts/autoresearch_verify/jx_h4/run_jx_h4_cpu_screen.py` (frozen judge)

### Real CPU results (`len(JEPA_X_SPECIALIST_REGISTRY) == 11`, disjoint splits `n = 48` each)

| Split | Baseline (`route_jepa_x_prompt`) | `JX-H4` Compact Head | Paired Δ (95% bootstrap CI) | OOD false-route | Latency (`ms/query`) | Decision |
|---|---:|---:|---:|---:|---:|---|
| `dev_slice_1` (Stage A, `n=48`) | `70.83%` (F1 `0.7507`) | **`83.33%`** (F1 `0.8423`) | `+12.50 pt` `[+4.17, +22.92]` | `0.0%` | `1.61 ms` | `keep` |
| `dev_slice_2` (T2b noise floor `2.08 pt`, T7 confirm, `n=48`) | `68.75%` (F1 `0.7293`) | **`85.42%`** (F1 `0.8738`) | `+16.67 pt` | `0.0%` | `1.63 ms` | `keep` |
| `hidden_vault` (Stage B `SingleShotHiddenVault`, `n=48`) | `72.92%` | **`93.75%`** (F1 `0.9368`) | `+20.83 pt` `[+10.42, +33.33]` | `0.0%` | `< 2 ms` | **`MET`** |

Honest caveats:
- Evaluated on a curated 192-prompt multi-domain benchmark (44 train + 48 dev1 + 48 dev2 + 48 hidden) covering all 11 specialists + OOD; real production traffic distribution must still be logged via `--cascade-log` before replacing the default keyword router globally.
- ECE on the hidden split is `0.277` (confidence is conservative due to `temperature=0.22` + hybrid keyword boost), leaving room for post-hoc Platt/temperature calibration on real logs.

## 2. Campaign `GW-H1` + `GW-H2` (Real E16 T4 Receipt Diagnostics + Hostile AST Guard)

Receipt: `artifacts/experiments/E_AUTORESEARCH_GWH12_CPU_ANALYSIS_2026-12-20.json`
Append-only log: `artifacts/experiments/results_gw_h1_h2_cpu.tsv`
Contract / Mutable file / Judge:
- `scripts/autoresearch_verify/gw_h1_h2/program.md`
- `scripts/autoresearch_verify/gw_h1_h2/gwaya_escalation_policy.py` (single mutable file)
- `scripts/autoresearch_verify/gw_h1_h2/run_gw_h1_h2_judge.py` (frozen judge)

### Real findings discovered on CPU from `artifacts/experiments/E16_gwaya_lite_t4_report.json` (`n = 257 × 3 = 771` T4 runs)

| Tier | Greedy `R4096` | Loop `L4096` | Diverse sample wins (`sample1+2`) | Entered repair | **Repair wins (`repair1..3`)** | Wasted round-3 calls | False-`VERIFIED` baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1.5b` | `64.59%` | `73.15%` (`415.5 s`) | `25` | `54` | **`0`** (`0.0%`) | `162` | `7.39%` (`15/203`) |
| `3b` | `72.76%` | `80.16%` (`693.8 s`) | `20` | `36` | **`1`** (`2.8%`) | `105` | `7.21%` (`16/222`) |
| `7b` | `81.71%` | `85.60%` (`1565.5 s`) | `13` | `25` | **`0`** (`0.0%`) | `75` | `5.17%` (`12/232`) |
| **Total** | — | `2674.8 s` | **`58`** | **`115`** | **`1` (`0.87%`)** | **`342`** | — |

Key takeaways:
1. **Repair rounds 1–3 rescued only 1 / 115 problems (`0.87%`)** across all three tiers while burning **342 wasted calls**; diverse initial sampling (`sample1` + `sample2`) rescued **58 problems**.
2. **E16 escalation ladder** (`1.5b → 3b → 7b` on visible failure) already achieved `85.21%` vs `85.60%` for `7b-only` (`McNemar p = 1.0`) in `78.4%` of the time (`1227.4 s` vs `1565.5 s`).
3. **Hostile AST audit finding (`GW-H4` wrapper)**: running the frozen 6-case hostile suite against untouched vendored `third_party/gwaya/ast_audit.py` blocked `5/6 (83.33%)` — `py_todo_marker` (`# TODO: finish` + `return 0`) passed raw AST parsing because Python's AST strips comments. Adding our read-only HiveMind wrapper (`audit_gwaya_candidate_with_wrapper`, leaving `third_party/gwaya/ast_audit.py` byte-identical to upstream v3.13.1) raised rejection to **`6/6 (100.0%)`**.
4. **CPU projection (`projection_only=True`)**: `gw_h1_h2_cut_wasted_repairs_v1` (`k_15b=4, repair_15b=0, repair_3b=1, repair_7b=0`) projects **`612.6 s` saved** across the 3 tiers; live Pass@1 and hidden false-`VERIFIED` rate MUST be measured on T4 after owner `"go"`.

## 3. Claude Code T4 Handoff Checklist (Execute ONLY after owner "go")

1. **Pre-flight checks (`AGENTS.md`)**:
   - Confirm `/opt/hivemind/t4/` is untouched.
   - Confirm `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits` reports **`>= 4,300 MiB`** free VRAM.
   - Confirm monthly GCP spend stays `<= 150 USD` (`scripts/d1_cost_estimate.py`); use Spot T4 only and stop/delete VM immediately after the run.
2. **Run `GW-H1/GW-H2` live T4 screen**:
   ```bash
   .venv/bin/python scripts/autoresearch_verify/gw_h1_h2/run_gw_h1_h2_judge.py \
     --mode t4-live \
     --owner-t4-go \
     --ollama-url http://127.0.0.1:11434 \
     --max-problems 64 \
     --receipt artifacts/experiments/E_AUTORESEARCH_GWH12_T4_LIVE.json
   ```
3. **Stage-B promotion**: run top-3 policies across 3 seeds on held-out MBPP-sanitized (`n=257`) / HumanEval (`n=164`) with `SingleShotHiddenVault` and verify hidden false-`VERIFIED` rate `<= 7.5%` (1.5B/3B) / `<= 5.5%` (7B).
4. **Keep pre-registered experiments decoupled**: do **not** run open-ended `autoresearch` tuning on the validation/test splits of **E17** (PR `#1207`) or **E7b** (PR `#1213`).
