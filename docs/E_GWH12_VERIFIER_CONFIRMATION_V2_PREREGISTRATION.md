# GW-H1/H2 verifier confirmation v2: pre-registration (2026-12-21)

Status: **registered, not run.** New document. The v1 pre-registration, its result, Stage A and `program.md` are unchanged.
Source: `docs/GWH12_NEXT_CONFIRMATION_PROPOSAL_2026-12-20.md` (owner decisions on its open points 2 and 3 are needed before the run; see "Owner go").

## Why
v1 (`docs/GWH12_VERIFIER_CONFIRMATION_RESULT_2026-12-20.md`) was NOT MET: with A (differential testing) the 1.5b tier had 8.3 % false-VERIFIED
(limit 7.5 %) and the 7b tier lost 3.0 points of visible pass@1 to the candidate policy (limit 1). 3b passed. B (property tests) changed nothing and is dropped.

## What was seen before registering (honest timeline)
* The per-tier v1 results above. The choices "E16 loop on 7b" and "three candidates on 1.5b" were made **after** seeing them, to fix exactly the two tiers
  that failed. They are tuned to v1; the new problems are what makes this a test.
* In the v1 receipt, 18/240 (1.5b), 7/258 (3b), 20/292 (7b) VERIFIED pairs were byte-identical programs (7 % overall). That is why a second candidate
  that is the same program as the first is now excluded (below): it costs little and such a pair adds nothing beyond the generated-input run.
* No problem of the set below has been run through any model, by E16, Stage A, v1 or this work. The runner was exercised only with `--fake`.

## Design (frozen)
* **VERIFIED := A on every tier**: the loop's accepted candidate (visible test, and the wrapper audit where the arm uses it) plus `need` further
  accepted candidates, each agreeing with the first on the generated inputs (`scripts/gwaya_property_layer.differential_check`, unchanged).
  `need` = 2 on 1.5b (agreement of three), 1 on 3b and 7b (two). B is not computed.
* **Further candidates**: samples at T = 0.7, top_p 0.95, indices 200.., from the original prompt. At most 3 draws per needed candidate (3 on 3b/7b, 6 on 1.5b).
  A draw counts only if it is accepted **and is a different program** (`ast.dump` equality; comments and layout do not make a different program) from the first
  candidate and from the other drawn ones. Same-program draws are skipped and use up a draw. Not enough distinct accepted candidates: AUDITED.
* **Per-tier policy** (candidate arm): 1.5b `k=4, repairs=0` and 3b `k=3, repairs=1`, both with the wrapper audit (the committed `gwaya_escalation_policy.py`);
  7b: the E16 loop (`k=3, repairs=3`, no wrapper audit). **Control arm on every tier**: the E16 loop, no wrapper audit, same VERIFIED meaning as the candidate arm.
  On 7b the two arms are the same loop, so "pass non-regression" is trivially satisfied there: it is not evidence about 7b.
* **Layer**: `scripts/gwaya_property_layer.py`, sha256 `a92145968a826cbec1e38638bc387d2c8bca4a01f79cb16df6b23a1f71c5fcd6` (the commit-831cc1d7 file; the runner refuses any other).
  Inputs: candidate code, prompt, visible assert, setup. Never hidden tests or reference solutions. The layer only relabels; it does not steer generation.
* **Models, loops, gates, ctx 4096, num_predict 512, seeds per prompt**: as Stage A and v1. One run, one seed (`20261222` for the problem order).
* **Set**: the MBPP `full/test` problems (500) that are not in `sanitized/test` (257): 243. Two of them (`mbpp-216`, `mbpp-217`) have the same normalised prompt text as a
  problem already run (Stage A, v1 or E16) and are removed, as v1 decontaminated: **241 problems**, order shuffled with seed 20261222.
  `sha256(json.dumps(ids))` = `c4b02065c63807e3aef1137befeb68e1f3d670453f9b3ec55f637ea0b478b7bf` (the runner refuses any other list, and refuses any id that
  is in the Stage-A `dev_ids`, the v1 confirmation, or `sanitized/test`).
  Caveat: `full/test` is the canonical public MBPP test split; the base models may have seen it in pre-training. This run cannot rule that out. After this set MBPP has no unused problems left.
* **Guards, unchanged**: false-VERIFIED rate (hidden failures / VERIFIED, point estimate) <= 7.5 % (1.5b), 7.5 % (3b), 5.5 % (7b); candidate visible pass@1 >= control - 1 point;
  at least 100 VERIFIED candidate-arm problems in a tier, else that tier is INCONCLUSIVE.

## Endpoints
* **Primary**: endpoint `a` on all three tiers. Verdict:
  * **MET**: all three tiers PASS.
  * **NOT MET**: at least one tier FAILs a guard.
  * **INCONCLUSIVE**: no tier fails but at least one is below the 100-VERIFIED floor. Meaning: that tier's guard was not tested and nothing is claimed about it; the other tiers'
    results are reported as measured but do not promote anything. The floor is not lowered and the set is not enlarged afterwards; a further confirmation would need another benchmark.
  With 241 problems the floor is a real risk on 1.5b: expected VERIFIED is about 120 (v1 had 220/398 with two-candidate agreement, and three-candidate agreement removes more), 3b about 155, 7b about 175.
* **Reported only (cannot promote)**: `visible` per tier; Wilson 95 % intervals; true-VERIFIED retained; the **ladder as a whole**, candidate arm, escalating 1.5b -> 3b -> 7b until a tier is VERIFIED:
  VERIFIED coverage, false-VERIFIED among ladder-VERIFIED, GPU seconds summed over the tiers tried; the same for a ladder started at 3b, and for 7b alone. The ladder is what a user gets; the comparison with 7b alone shows whether climbing is worth it.
* Counts of skipped same-program draws and of non-accepted draws are in the receipt.

## What a PASS would and would not mean
* Would mean: on 241 MBPP problems not previously used by us, one seed, the per-tier policy lets differential testing label candidates VERIFIED with a false-VERIFIED point estimate within the limits, with no
  loss of visible pass@1 beyond 1 point on 1.5b/3b, and at least 100 VERIFIED per tier.
* Would not mean: that the true false-VERIFIED rate is within the limits (the guard is a point estimate; at about 120 / 155 / 175 VERIFIED a true rate **at** the limit passes about half the time,
  and a true 4.5 % rate on 7b misses 5.5 % about 28 % of the time, a true 7 % passes about 20 %; so a NOT MET is also weak evidence); that it holds beyond MBPP, other seeds, or HumanEval-style tasks;
  that A is a proof of correctness; that the tuning (policy chosen after v1) generalises. It changes no served default by itself. A PASS on a subset of tiers promotes nothing.

## Kill criteria (the run is aborted and reported as aborted; nothing is changed and rerun)
* Hard-stop time (`--hard-stop-utc`, required): no new problem is started after it. The run keeps a checkpoint (`<receipt>.partial.jsonl`), writes no receipt, and may be resumed with the **same command and
  the same commit** (the checkpoint header must match: ids hash, layer hash, commit, policy). Progress is printed as counts only, no rates, so a resume decision cannot depend on interim results.
* Free VRAM below 4,300 MiB at any problem boundary, a foreign model resident, a refused or lost GPU lease, an unavailable sandbox, an uncommitted change in `scripts/`, `src/`, `third_party/` or this document, or an existing receipt: the runner stops (or refuses to start).
* A crash is a stop, not a verdict. No threshold, layer setting, endpoint or policy is changed after the run starts.

## Cost (estimate, not measured)
From v1: 8,700 s wall for 398 problems, of which about 7,070 s of unique generation (control loops plus extra draws; the candidate arm shares cached draws), x 1.23 overhead.
v2 changes: 7b candidate arm is the control (no extra cost); 1.5b needs up to 6 draws instead of 3 and a 4th initial sample; same-program draws are replaced by further draws (+5 %).
Scaled to 241 problems: **about 1.6 h of T4 (range 1.3 to 2.2 h)**, of which 7b about 60 %. The T4 is not touched by this document or by the tests.

## Command (owner go required; do not run without it)
From a clean checkout of a commit containing this document and the runner, on `socreateai-agora-hermes-node1`, Ollama serving the three models, shared lease free, no foreign model resident, at least 10,300 MiB free VRAM at start:

```bash
cd <checkout>
/home/callensxavier_gmail_com/venv/bin/python scripts/autoresearch_verify/gw_h1_h2/run_gwh12_verifier_confirmation_v2.py \
  --owner-t4-go --hard-stop-utc <ISO UTC, 5+ minutes before the next queue> \
  --receipt artifacts/experiments/E_AUTORESEARCH_GWH12_VERIFIER_CONFIRMATION_V2_T4.json
```
CPU wiring check, not evidence: `... run_gwh12_verifier_confirmation_v2.py --fake --receipt /tmp/fake_v2.json`.

## Owner go
Needed before any run: acceptance of the per-tier policy (7b on the E16 loop; 1.5b on three-candidate agreement), of the 241-problem set (243 minus two text duplicates), of the same-program exclusion, and the hard-stop time.
Any change is a commit to this document before the run.
