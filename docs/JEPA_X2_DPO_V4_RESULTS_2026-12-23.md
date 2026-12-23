# JEPA-X² DPO v4 on length-neutral data: results (2026-12-23)

Pre-registration: `docs/E_JEPAX2_DPO_V4_PREREGISTRATION.md` (HiveMind PR #1257, merged before the run; owner-chosen modest margin +0.01).
Data: `candidates_v3` (length-neutral; manifest `E_JEPAX2_CANDIDATES_V3_2026-12-22.json`). Runner `scripts/dpo_v4_run.py`, recipe c1
(norm-DPO, beta 0.5, lr 2e-5, label smoothing 0.05, 400 steps, LoRA on Qwen2.5-Coder-7B-Instruct NF4), seeds 20261223–25, all three
seeds trained before the held-out set was touched, held-out scored once. T4, 23 Dec 07:16 → 09:46 UTC.

## Verdict: MET in Quantum and in Bio

Held-out AUROC (valid vs near-miss candidates), cluster bootstrap 10,000, 95 % CI.

| Domain | Seed | Adapter | Base | Length-only | Δ vs base [CI] | Δ vs length-only [CI] |
|---|---|---|---|---|---|---|
| Quantum (48 clusters, 173/173) | 1 | 0.711 | 0.601 | 0.505 | +0.111 [0.060, 0.164] | +0.207 [0.152, 0.276] |
| | 2 | 0.684 | 0.601 | 0.505 | +0.083 [0.024, 0.149] | +0.179 [0.123, 0.251] |
| | 3 | 0.724 | 0.601 | 0.505 | +0.124 [0.070, 0.181] | +0.219 [0.164, 0.291] |
| Bio (36 clusters, 135/135) | 1 | 0.740 | 0.572 | 0.505 | +0.168 [0.111, 0.235] | +0.236 [0.179, 0.301] |
| | 2 | 0.741 | 0.572 | 0.505 | +0.169 [0.110, 0.235] | +0.237 [0.184, 0.298] |
| | 3 | 0.746 | 0.572 | 0.505 | +0.173 [0.122, 0.230] | +0.241 [0.186, 0.304] |

Rule (pre-registered): seed 1 CI lower bounds > 0 against both the base model and length-only, and point gain over the better of the
two ≥ +0.01; seeds 2 and 3 point gain > 0. Both domains meet it; the length-matched subset is the whole set (data built length-neutral).

## Reading
- This is the first JEPA-X² result that survives the length control. On the earlier data (20–22 Dec) the apparent gains were mostly a
  length shortcut (DPO v2, v3: NOT_MET). Here length alone is at chance (0.505) and the adapters gain +0.08 to +0.17 AUROC over the base.
- Limits: one recipe; the evaluation ranks candidates and does not measure generation; 4 Quantum and 3 Bio held-out clusters were part
  of the v3 inner validation used to rank recipes (disclosed in the pre-registration); Bio has 36 held-out clusters (target 48 not
  reachable with local data); training sets are small (368 / 306 pairs); no regression test on other domains yet.
- Published (owner request, 23 Dec): Zenodo JEPA-X & GWAYA v2.2.0, 10.5281/zenodo.25561187; Hugging Face `callensxavier/jepa-quantumlm-v1` and `jepa-biolm-v1`, folder `dpo-v4-20261223`.
- Next: integrate the judge with the GWAYA verifier on one T4 (junior companion for Hermes), then extend to Lean and Rust with modest
  pre-registered thresholds.

## Other results of 20–23 December (same period, for completeness)
- GWAYA v3 (HumanEval, 160 problems): NOT_MET overall; 7b alone PASS at 5.3 % false-VERIFIED (6/114); 3b 12.5 % and ladder 11.1 % FAIL.
- JEPA-X³ X3-2: NOT_MET (good views beat bad views +0.115, but not surface-matched pairs, −0.002); revised surface-hard plan registered.
- E7b-2 (looped backbone, 100M tokens): NOT_MET (learned depth prior worse than fixed depth); looped arms 7–12 % lower perplexity than
  an untied model of the same memory (one seed for the untied model).
- DPO v3 sweep (21–22 Dec, earlier data): NOT_MET in both domains.
