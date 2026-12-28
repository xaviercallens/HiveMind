# E-X4-GWAYA-E2E, amendment 2: arm S3 — cross-tier differential judge + escalation (28 December 2026)

Status: **registered, not run.** Written after the Arm `S2` development run of 28 December 2026 (`artifacts/experiments/E_X4_GWAYA_E2E_DEV_S2_2026-12-28.json`, V2-verified) and before any run of Arm `S3`. The 162-problem test split has **not** been touched. The original protocol (`docs/E_X4_GWAYA_E2E_PREREGISTRATION.md`), Amendment 1 (`docs/E_X4_GWAYA_E2E_AMENDMENT_S2.md`), and `gwaya_property_layer.py` (`LAYER_SHA256`) are unchanged.

## Why

On the 81 development problems (`#1328`), Arm `S2` kept **65 of 66** correct answers of `R` (`0.985`, well above the `0.87` dev→test proposal bar) and lowered wrong accepted answers from `8/74` (`10.81 %`) to `6/71` (`8.45 %`) with zero new wrong answers. However, `8.45 %` still misses the amendment's `<= 7.5 %` pass bar by `1` problem.

Inspecting all six surviving wrong answers (`mbpp-121, mbpp-179, mbpp-217, mbpp-219, mbpp-22, mbpp-60`) revealed a single structural pattern:
- Every one passed with `a_reason = "candidates agree"`.
- **4 of the 6** (`mbpp-22, mbpp-217` at `1.5b`; `mbpp-121, mbpp-179` at `3b`) were accepted because a small model agreed **with itself** on the differential check; only `2` (`mbpp-219, mbpp-60`) were accepted by `7b` agreeing with itself.

## Definition

**`S3` = `S2`, except every non-top tier is checked differentially by the next larger tier instead of by itself:**

1. Arm `R` produces an initial candidate at tier `t` (`1.5b`, `3b`, or `7b`). If `R` fails the visible test, `S3` abstains with zero extra GPU calls.
2. Judge A (`gwaya_property_layer.differential_check`, unchanged `LAYER_SHA256`) draws its second candidate from **`judge_tier_for(t)`**:
   - `1.5b` candidate → verified by **`3b`**;
   - `3b` candidate → verified by **`7b`**;
   - `7b` candidate → verified by **`7b`** (same as `S`/`S2`).
3. If the cross-tier differential check returns `VERIFIED`, `S3` accepts immediately.
4. If it returns `AUDITED` (the larger tier disagrees on generated inputs or produces no passing second candidate), `S3` escalates the ladder to `above = LADDER[LADDER.index(t) + 1:]` and repeats until a candidate is confirmed or all tiers are exhausted (abstain).

No new model is downloaded, no hidden test is used, and no model larger than `7b` is called.

## Known Risks (Stated Before Any Run)

- Cross-tier disagreement can reject a few correct `1.5b`/`3b` answers and force extra `3b`/`7b` calls, increasing GPU time (`~30–45 min` on dev vs `15.5 min` for `S2`).
- Cross-tier checking within the same Qwen2.5-Coder family cannot eliminate cases where `7b` itself agrees with itself on a wrong answer (`mbpp-60`, `mbpp-219`) or where `3b` shares a blind spot with `1.5b`.

## Telemetry Fix Included

`Runner._guard()` now records the lowest probed free VRAM observed **during** model execution (`min_free_vram_mib`) directly inside the sealed receipt JSON (previously only `free_vram_before_mib` and `free_vram_after_mib` were saved). Runs without `S3` keep their exact previous `config_sha256` (`4eda588f...` for `R,S,T,U`; `81397aec...` for `R,S,S2`), verified by unit tests.

## Rules (All Thresholds Are Proposals — Owner Sets Them Before Any Test Run)

| Question | Rule |
| :--- | :--- |
| Does `S3` pass on test? | Same four `S_*` limits against `R`: `>= 100` accepted, `<= 7.5 %` wrong, `FV(S3) < FV(R)`, lower 95% bound of retention `>= 0.80`. |
| Does `S3` replace `S2`? | `S3` passes AND `FV(S3) < FV(S2)`. |
| When is `S3` proposed over `S2` for the one-shot test split? | Only if on `dev`, `S3` keeps `>= 0.87` of `R`'s correct answers AND reaches `<= 7.5 %` wrong accepted answers (`< S2`'s `8.45 %`). |

## Run Command (Dev Split Only — Test Split Closed Until Owner Explicit GO)

```bash
python3 scripts/x4_gwaya_e2e_eval.py --split dev --owner-t4-go --arms R,S2,S3 --receipt artifacts/experiments/E_X4_GWAYA_E2E_DEV_S3.json
```
