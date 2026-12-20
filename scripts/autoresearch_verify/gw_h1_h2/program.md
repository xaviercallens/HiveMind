# AutoResearch-Verify: GW-H1 & GW-H2 GWAYA Policy Screen (CPU Prepared → T4 Handoff to Claude Code)

Status:
- **CPU analysis & hostile-suite verification**: READY & EXECUTED (`0 MiB` VRAM, `0 USD` GCP).
- **Live T4 GPU screen (`--mode t4-live`)**: **WAIT FOR OWNER "GO"** (enforced fail-closed by `--owner-t4-go` + `nvidia-smi >= 4,300 MiB` free VRAM guard).

## Empirical Motivation from Real E16 T4 Receipts (`artifacts/experiments/E16_gwaya_lite_t4_report.json`)
Across `771` real T4 problem runs (`257 × 3` tiers: `1.5b`, `3b`, `7b`):
- Diverse initial sampling (`sample1` + `sample2`) rescued **58 problems** (`25` on 1.5B, `20` on 3B, `13` on 7B).
- Repair rounds `1–3` rescued **only 1 problem out of 115** entering repair (`0.87%` yield: `0/54` on 1.5B, `1/36` on 3B, `0/25` on 7B) while burning **342 wasted repair calls** (`114 × 3`).
- Escalation ladder (`1.5b → 3b → 7b` on visible-test failure) already matched `7b-only` (`85.21%` vs `85.60%`, `McNemar p = 1.0`) in `78.4%` of the time even *before* removing the wasted repair rounds.
- False-`VERIFIED` baseline (`fp / verified_visible`): `7.39%` (1.5B), `7.21%` (3B), `5.17%` (7B).

## 3-File Contract
1. **Contract (frozen)**: `scripts/autoresearch_verify/gw_h1_h2/program.md` (this file).
2. **Judge (frozen)**: `scripts/autoresearch_verify/gw_h1_h2/run_gw_h1_h2_judge.py`.
   - Never edits `third_party/gwaya/ast_audit.py` (invoked read-only via `run_gwaya_ast_audit`).
   - Enforces **100% rejection** on the frozen hostile/incomplete-body suite (`HOSTILE_GWAYA_AUDIT_CASES`) on every trial.
   - Enforces `AGENTS.md` T4 VRAM floor (`>= 4,300 MiB` free) and never touches `/opt/hivemind/t4/`.
3. **Single mutable file**: `scripts/autoresearch_verify/gw_h1_h2/gwaya_escalation_policy.py` (`CANDIDATE_POLICY` only).

## Stage A / Stage B Protocol (for Claude Code on T4 after owner "go")
- **Stage A (Screening on dev split, <= 10 trials, fixed prompt/token cap)**:
  - Primary metric: `penalized_efficiency = visible_pass_at_1 / (gpu_seconds + timeout_count * timeout_penalty_seconds)`.
  - Guards:
    1. Hostile AST suite block rate = `100%` (strict fail-closed).
    2. `visible_pass_at_1` non-regression vs E16 baseline (within `<= 1.0 pt` on any tier).
    3. `free_vram_mib >= 4,300` before and after trial.
    4. `allow_math_input_injection == False` on `Math PoT` / `Lean 4` routes (Part I math-vs-code guard).
- **Stage B (Promotion on frozen hidden split, 3 seeds, `SingleShotHiddenVault`)**:
  - Top-3 Stage-A policies evaluated on held-out hidden tests (MBPP-sanitized `n=257` / HumanEval `n=164`, paired McNemar + paired bootstrap 95% CI).
  - Hard guard: hidden **false-`VERIFIED` rate** must stay `<=` E16 baseline (`<= 7.5%` 1.5B, `<= 7.5%` 3B, `<= 5.5%` 7B).

## Handoff Command for Claude Code (ONLY after owner says "go" on T4)
```bash
# 1. CPU preflight check (hostile AST suite + E16 receipt anchor)
.venv/bin/python scripts/autoresearch_verify/gw_h1_h2/run_gw_h1_h2_judge.py --mode cpu-analysis

# 2. Live T4 screen (requires explicit --owner-t4-go and >= 4,300 MiB free VRAM)
.venv/bin/python scripts/autoresearch_verify/gw_h1_h2/run_gw_h1_h2_judge.py \
  --mode t4-live \
  --owner-t4-go \
  --ollama-url http://127.0.0.1:11434 \
  --max-problems 64
```
