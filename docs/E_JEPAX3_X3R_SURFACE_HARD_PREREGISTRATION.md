# E17-R: JEPA-X³ "good views" with surface-hard views (X3R), pre-registration

**Status: DRAFT (written 23 December 2026). It is registered only when the owner merges it.** Until then nothing here binds, and no GPU
work is authorised. Phase X3R-1 (training) also needs a separate "go" from the owner after the merge.

Nothing was trained and no model was run to write this file. The only computation was on CPU over existing data. It was phase X3R-0
on the existing X3-1 export (54 s wall, numpy only). Receipt: `artifacts/experiments/E_JEPAX3_X3R0_SURFACE_HARD_2026-12-23.json`,
from `scripts/jepax3_x3r0_surface_hard.py`. Order of events, stated honestly:
1. I looked at the counts of positive pairs available in train, val and test, meaning how many classes have two renderings with
   distant gate multisets. No surface-baseline R@1 was looked at.
2. I fixed the rules (thresholds, canonicalisation, gallery, hard-negative rule, G0''' bounds) as constants of the script and committed
   them, in commit `52452175`.
3. I ran the script once. It produced the counts and G0''' on **validation only**. No surface baseline was computed on test.

When this file is merged, its SHA-256 should be recorded in `ROADMAP.md`. That step is left to the owner: this PR does not touch
`ROADMAP.md`. Any later change goes in a dated amendment at the end of this file.

The E17 verdicts are unchanged. **X3-2 stays NOT_MET** (`E_JEPAX3_GOODVIEWS_X3_2_2026-12-22.json`). E17-R is a new experiment with
its own gates. It does not re-score or relabel X3-2.

## 1. Diagnosis of X3-2 (from the receipts)

| Quantity (test, 3 seeds) | Value |
|---|---|
| R@1 A / B / C | 0.173 / 0.057 / 0.175 (chance 0.0004) |
| G1 A − B | +0.115 [0.088, 0.141], pass |
| G2 A − C | −0.002 [−0.022, 0.018], **fail** → NOT_MET |
| G0'' gate-multiset baseline, R@1 on **validation** | **0.680**, and TF-IDF 0.104, nuisance 0.037 |

Reading, per LL-2026-12c §1: the control that matches the surface is what decides. Three features of the X3-2 design make it hard to
tell an oracle-equivalence effect from a surface effect. They are hypotheses about *why*. They are not a new verdict.

- **(a) The evaluation could be solved by counting gates.** Each circuit is stored twice, as OpenQASM text and as Qiskit-Python text.
  The protocol counts any other rendering of the query's class as a hit, and the other-language twin of the same circuit is one of
  them. G0'' used gate names literally. For the `ibm` and `rot_cx` bases, and for most rewrites, the twin's literal multiset is
  already identical; only `u`/`u3` and `cp`/`cu1` are spelled differently in the two languages. Transpilations to the same basis at
  different optimisation levels also have near-identical multisets. Gate counting therefore reached R@1 = 0.680 on
  validation, about four times the trained encoders (0.17 on test; different splits, so this is an indication only).
- **(b) Half of arm A's positives were wrong-world.** `ARM_A_FAMILY_PROB = 0.5` in `scripts/jepax3_x32_trainer.py`: with probability
  0.5 the positive was a rendering of *another* class of the same family instance, at loss weight 0.3. That family instance shares
  the core circuit, but it is not the same unitary. Arm A was therefore partly a surface-pairing arm itself.
- **(c) Arm C's positives were often close in surface.** Arm C was matched on (n, gate count, depth). On the existing pairs, measured
  in X3R-0: median canonical gate-multiset cosine 0.68, with 33 % of pairs at ≥ 0.95. Its positives were close in surface, which
  suits an evaluation that surface solves.

## 2. Surface-hard views: data design

### 2.1 Definitions (fixed in `scripts/jepax3_x3r0_surface_hard.py`)

- **Canonical gate multiset** of a rendering:
  - parse the gate names from the text, with the parser of G0'' (`scripts/jepax3_g0pp.py`);
  - map `u3 → u` and `cu1 → cp`;
  - count each name and L2-normalise the counts.

  *Gate-multiset cosine* is the cosine of two such vectors. The canonical form is the stronger baseline, so it is the one that
  defines hardness. The literal form of G0'' is still reported.
- **Surface-hard positive pair:** two renderings of **one** unitary class, with gate-multiset cosine **≤ 0.5**.
  - Equivalence is the X3-1 oracle: dense comparison up to global phase, with Stim cross-checks for the Clifford classes.
  - In practice nearly all such pairs come from **disjoint basis-gate sets**. The usual case is `u_cz` ({u, cz}) against `ibm`
    ({rz, sx, x, cx}) or `rot_cx` ({rx, ry, rz, cx}), or a textbook rewrite against a transpilation. The median designated pair has
    cosine 0.
- **Hard negative** of a query: a rendering of **another** class with gate-multiset cosine **≥ 0.95** and a token length within
  **± 10 %** of the query.
  - Another class means a non-equivalent unitary. The X3-1 generator resamples any class whose unitary equals an earlier class with
    the same n, up to global phase (`generate_classes`, `seen[n]`), and this guarantee is what the definition relies on.
  - Same-family siblings, which share the core circuit, are hard negatives too.
- **Designated evaluation pair** of a class, for validation and test. Among the class's surface-hard pairs, take the one with:
  - first, the smallest |ln(tokens_a / tokens_b)|;
  - then, the smallest cosine;
  - then, the smallest sha256 of the two `(class_id, circuit, lang)` keys.

  Matching the lengths removes the length shortcut. Classes without a surface-hard pair are left out of evaluation.
- **Where hard negatives act.** The trainer's loss is prediction plus SIGReg, with no negatives, as in X3-2. Hard negatives
  therefore act only through the evaluation gallery. They are not used in training.
- **Evaluation (per-query gallery).** Each of the two designated renderings is a query.
  - Its gallery is its partner, **plus every kept rendering of every other class** in the split, hard negatives included. That is
    about 2,500 candidates, so chance is about 0.0004.
  - The other renderings of the query's **own** class are removed. They count neither as hits nor as misses, which removes the
    same-circuit twin.
  - A hit means the partner is ranked first. Ties count as the expected hit under random tie-breaking.
  - R@1 of a class is the mean over its 2 queries. The split value is the mean over classes. MRR is computed the same way.
  - **Trained arms and surface baselines use this same function** (`surface_hard_retrieval`).

### 2.2 What the existing data supports (X3R-0 receipt, real counts)

The renderings are those kept by E17 Amendment 1 (A3: ≤ 512 Qwen2.5-Coder tokens, at least 2 renderings per class; A4). Split counts
are identical to the G0'' receipt: train 2,112 classes and 40,789 renderings, val 128 and 2,535, test 120 and 2,282.

| | train | val | test |
|---|---|---|---|
| classes | 2,112 | 128 | 120 |
| classes with ≥ 1 surface-hard pair (cos ≤ 0.5) | **1,978** | **120** | **112** |
| classes with two **disjoint** gate sets | 1,928 | 118 | 112 |
| surface-hard pairs (all, within class) | 278,171 | 17,503 | 15,193 |
| designated pairs: cosine min / median / max | 0 / 0 / 0.50 | 0 / 0 / 0.42 | 0 / 0 / 0.50 |
| designated pairs: \|ln length ratio\| median / p90 | 0.008 / 0.28 | 0.005 / 0.28 | 0.007 / 0.25 |
| designated pairs: QASM+Python / same language | 835 / 1,143 | 63 / 57 | 50 / 62 |

- **What drops out.** `qft-5` has no surface-hard pair in any split. Before A3, each of its val classes has 20 renderings, including
  `ibm`/`u_cz`/`rot_cx` transpilations at O0 and O1. After A3 (> 512 tokens excluded), only the four rewrites remain (`source`,
  `id_hzh`, `id_two_qubit`, `id_reorder`). They share one gate set, so no pair reaches cosine ≤ 0.5. Counted on the existing views,
  but not stored in the receipt. Two `qft-4` train classes also have no pair. Test has no `stabilizer-2`, which A4 removed. Every remaining kind × n has 8 classes in val
  and in test. Both evaluation splits stay above the 96-class floor (120 and 112).
- **Threshold sensitivity** (exploratory, computed during drafting, not in the receipt). The number of classes with a pair is the
  same for every cutoff from 0.3 to 0.7 (val 120, test 112), so the 0.5 threshold is not a tuned value.
- **Most frequent designated provenance pairs (val).** `id_hzh+rot_cx-O1` 20, `ibm-O1+u_cz-O1` 15, `ibm-O0+u_cz-O1` 13,
  `id_two_qubit+rot_cx-O1` 9.

**Hard negatives exist in the data already; no generator change is needed for them.** Counts are per designated query; a hard
negative has cos ≥ 0.95 and a length within ± 10 %.

| | train (3,956 queries) | val (240 queries) |
|---|---|---|
| queries with ≥ 1 hard negative | 3,949 | 234 |
| hard negatives per query, median (p10, p90) | 422 (77, 1,100) | 27 (3, 73) |
| of which same-family siblings, median | 23 | 7 |
| queries with ≥ 1 other-class rendering with an **identical** multiset | 2,724 | 92 |

**Arm C' supply (train).** For each designated-pair anchor, a C' partner must satisfy all of the following:
- it belongs to another class;
- it has the same n, provenance and language as the true partner;
- its gate-multiset cosine to the anchor is ≤ 0.5;
- its length is within a factor 1.25 of the true partner.

3,955 of 3,956 anchors have at least one such partner (median 131 candidates, p10 53), and 3,930 have one in the same family. This
count covers only the 3,956 designated-pair anchors. The A' sampler draws from all 278,171 surface-hard train pairs, so the supply over
that space is computed at X3R-0, before X3R-1.

**Conclusion: the existing X3-1 data supports the design without any generator change.** There is one exception, the test split; see
§2.3.

### 2.3 Test split: fresh families (recommended precondition)

The 120 test classes were already scored once by trained models in X3-2. While drafting this design I also looked at their
positive-pair counts. Re-using them would not leak anything into training, but it gives the experimenter freedom that a clean test
should not.

**Minimal generator change:** add one family variant, v8, as a new test split. In `scripts/jepax3_x31_goodviews.py` this means
`TEST_VARIANTS = (8,)`, with the same seed, 8 classes per family and the same rewrites, transpilations and oracle. Because
`generate_classes` runs train, then val, then test, and keys every random draw by family, the train and val classes and renderings
are reproduced identically.

To check this, the train and val rows of the new `views.jsonl` must hash to the same value as the old ones; the check is part of
X3R-0. The `seen[n]` deduplication still guarantees that no new test unitary equals a train or val unitary. Core circuits are a separate
matter. A4's `COLLISION_CORES` is hard-coded to v6 and v7, so the X3-1 core-collision check must be re-run for every v8 core against
all train and val cores. A colliding v8 family is dropped from test by the A4 rule. Expected yield: **112 to 120** evaluable test
classes, which is 15 kind × n families (all but `qft-5`) × 8 classes, minus any family dropped for a collision. That is above the 96
floor. If fewer than 96 test classes have a designated
pair, the verdict is NOT RUN.

The old v7 test split is then retired and never scored again. Re-using v7 instead is possible, but the owner has to choose it, and it
then becomes a declared limitation.

## 3. Gate G0''' (data, before any training)

G0''' is computed on **validation only**, with the per-query gallery of §2.1. Six surface baselines are computed from the text alone,
without the oracle:

| Baseline | Definition | R@1 (val, computed 23 Dec) | MRR |
|---|---|---|---|
| B1 TF-IDF | character 3–5-grams, as in G0'' | **0.000** | 0.002 |
| B2 gate multiset, canonical | §2.1 | **0.000** | 0.001 |
| B2-literal | as in G0'' | 0.000 | 0.001 |
| B3 nuisance | one-hot of language, n and token-length quartile of train, as in G0'' | 0.005 | 0.012 |
| B4 structural counts | n, number of 1-, 2- and 3-qubit gates, depth and tokens, z-scored on train; score = −Euclidean distance | 0.008 | 0.026 |
| B5 interaction multiset | n plus the multiset of unordered qubit pairs and triples touched by multi-qubit gates | **0.173** | 0.190 |

**Rule:** max R@1 over B1, B2, B2-literal, B4 and B5 must be **≤ 0.30**; R@1 of B3 must be **≤ 0.10**; and val and test must each
have ≥ 96 classes with a designated pair. Otherwise the verdict is NOT RUN.

**Value: G0''' = PASS.** The best surface baseline is B5 at 0.173, the nuisance baseline is at 0.005, and there are 120 val and 112
test classes. Receipt `E_JEPAX3_X3R0_SURFACE_HARD_2026-12-23.json`, with views SHA-256 `1956ba0a…`.

How to read these numbers:
- **B2 and B1 at 0 are near-guaranteed by construction.** Positives were selected to be gate-multiset-distant, and every query has
  dozens of hard negatives. The informative values are the baselines that were **not** used for the selection: TF-IDF, structural
  counts and, above all, **B5**.
- **B5 is the real surface competitor.** Transpilation changes which gates are used, but it largely keeps which qubits interact, so
  interaction counting still retrieves 17 % of partners. B5 is part of "the best surface baseline" in G2' below.
- The X3R-0 computation is deterministic. If the test split is regenerated (§2.3), validation is unchanged, so G0''' must reproduce
  the same values; it is re-run to a new receipt path and compared. The thresholds, the definitions and the data rules are not
  changed after this value.

## 4. Arms

All arms carry over from E17 Amendment 2 unchanged: the same encoder (BERT-small class, 4 layers, hidden 512, from scratch), SIGReg
λ = 0.05, the optimiser, batch 128, at most 512 tokens and 1,500 steps, and seeds 1, 2 and 3 with the same initialisation per seed
across arms.

| Arm | Positive pairs | Role |
|---|---|---|
| **A' (good views, surface-hard)** | anchor drawn uniformly from train renderings that have ≥ 1 surface-hard partner in their class; positive drawn uniformly from those partners (cos ≤ 0.5); weight 1.0; **no family edges** | treatment |
| **C' (wrong world, matched in surface relation)** | the A' pair (a, b) is drawn with the same random stream, then b is replaced by b′ drawn uniformly from train renderings of **another** class with the same (n, provenance, language) as b, cos(a, b′) ≤ 0.5 and \|ln(tokens_b′/tokens_b)\| ≤ ln 1.25; if none exists, the anchor is redrawn (deterministically) | control |
| Untrained encoder | the seed's initial weights (step 0), scored on the same split | floor (free) |
| Surface baselines B1–B5 | §3, computed **on the test split** at scoring time, with the same function | surface reference |

Judgement calls, each with its reason:
- **C' is matched to A' in the surface relation of the pair, not in the absolute surface statistics.**
  - "As before" in X3-2 meant: wrong-world positives with the same surface as the treatment's positives.
  - In X3R the treatment's positives are far apart in surface, typically a translation across bases.
  - A C' matched on (n, gate count, depth), as in X3-2, would be close in surface. A beating it could then come from A learning
    basis invariance alone.
  - C' therefore keeps everything about the pair except the world: the same basis translation, the same language pattern and similar
    lengths. Only whether a and b are the same unitary changes.
- **The family edge of A is dropped.** This is a declared change from E17 §4.2. The reasons are diagnosis (b) and the fact that
  same-family siblings are now hard negatives in evaluation.
- **Arm B is dropped.**
  - Its question was whether good views beat bad views, and G1 of X3-2 already answered it: +0.115 [0.088, 0.141], 3/3 seeds. It is
    not the open question.
  - Dropping B saves a third of the GPU time.
  - G3 and G4 move their reference from B to C'.
  - The untrained encoder is a cheaper sanity floor than a trained B.
- **The X3-2 arm C (old matching rule) is not run.** It can be added as an optional third arm (3 more runs, about 41 min) only if the
  owner asks before X3R-1.

Secondary measures, reported but never gating: R@5 and MRR; the X3-2 retrieval protocol (any same-class hit) on the same test split,
for continuity; H3 cross-rendering R@1 after Procrustes on train; nuisance probes; RankMe.

## 5. Gates (fixed before X3R-1)

The statistics are those of E17 §4.6:
- per class, take the mean over the 3 seeds of the per-class R@1;
- bootstrap 10,000 times over test classes, with the 95 % percentile CI;
- differences are paired, on the same resampled classes;
- the surface baselines are deterministic per class and enter the same resample.

| Gate | Condition |
|---|---|
| G0''' data | §3 holds (computed: PASS on the existing val), and the test split has ≥ 96 evaluable classes |
| **G1' primary** | R@1(A') − R@1(C') **≥ +0.01** and 95 % CI lower bound **> 0** |
| **G2' surface** | R@1(A') − R@1(best surface baseline on the **same test split**) **> 0** with 95 % CI lower bound **> 0**. The best baseline is the one with the highest test R@1 among B1, B2, B2-literal, B4 and B5, chosen on test because the comparison is on test; B3 is excluded because it is bounded separately |
| G3 no collapse | RankMe(A') ≥ 0.4 × RankMe(C') |
| G4 consistency | R@1(A') − R@1(C') > 0 for each of the 3 seeds |
| Floor | max(R@1(A'), R@1(C')) ≥ 0.03, about 70 times chance. The floor only decides whether G1' can be read; it never turns a G2' failure into anything other than NOT_MET |

| Verdict | Rule |
|---|---|
| **MET** | G0''' holds, G1' to G4 hold, and the floor holds |
| **NOT_MET** | G0''' holds and G2' fails (whatever the floor); **or** G0''' and the floor hold and G1' fails |
| **INCONCLUSIVE** | G1' and G2' hold but G3 or G4 fails; **or** G2' holds while the floor fails (A' − C' is then reported but not read) |
| **NOT RUN** | G0''' fails, a precondition in §7 is missing, or the budget probe falls below the step floor |

- The untrained encoder's R@1 is reported. If R@1(A') does not exceed it, this is stated next to the verdict; it is not an extra gate.
- MET promotes nothing to the shipped specialists, the router or the fusion. It only allows a separate pre-registration of X3-3
  (Pass@8 with the 2-turn loop).
- NOT_MET is published like MET (receipt, roadmap entry, lesson). We do not re-run with new settings to chase a gate.

## 6. Cost and run order

| Phase | Content | Approval | Resources |
|---|---|---|---|
| X3R-0 | (i) generate the fresh v8 test split, if the owner keeps §2.3, and verify the train/val hashes are unchanged; (ii) re-run `scripts/jepax3_x3r0_surface_hard.py`: counts, designated pairs and G0''' on val, which must reproduce §3; (iii) write the test-split pair list. No baseline on test yet | after this file is merged | CPU only, about 1 min (generation: CPU, minutes; X3-1 needs qiskit and stim) |
| X3R-1 | train A' and C' × 3 seeds; select checkpoints on validation once; then score the test split once, with trained arms, untrained floor and surface baselines B1–B5 | **separate owner "go"** | local T4 under the GPU lease, VRAM floor 4,300 MiB, `/opt/hivemind/t4/` not touched; no new GCP resource |

Measured X3-2 timings (same encoder, steps and batch):
- one training run took 803 to 829 s of wall time, about 13.6 min;
- the whole launch, 9 runs with probe and evaluation, took 2 h 09 min (14:34 to 16:43 UTC);
- the 50-step probe ran at 0.57 s per step.

Estimates:
- **6 runs** (A' and C' × 3) come to about 6 × 13.6 min ≈ 1 h 22 min of training, or **about 1 h 30 min end to end**;
- with the optional old arm C, 9 runs come to about 2 h 10 min;
- the 3.0 h cap and the A2 step-reduction rule of E17 Amendment 1 still apply, with a floor of 1,000 steps.

GCP cost is about zero, because the GPU is the local T4 of the running VM, so the run stays within the 150 USD monthly target.

## 7. Preconditions (trainer changes, not written in this PR)

1. **Retrieval:** checkpoint selection on validation and the test scoring use `surface_hard_retrieval` with the designated pairs from
   the X3R-0 receipt. The X3-2 protocol is computed only as a secondary measure.
2. **Arm A' sampler:** surface-hard positives only (cos ≤ 0.5), with no family edge.
3. **Arm C' sampler:** as in §4, sharing A''s random stream for the anchor and the true partner. **Both arms use one anchor set:**
   any (anchor, partner) draw that has no C' candidate is redrawn in both A' and C'. The size of the excluded set is reported.
4. **Arms:** drop B, and add scoring of the untrained (step-0) encoder per seed.
5. **Surface baselines B1–B5** computed on the test split inside the scoring step, after the checkpoints are frozen. They enter the
   bootstrap for G2'.
6. **Gate constants:** G1' 0.01, G2' > 0, G3 0.4 × C', G4 versus C', floor 0.03. The receipt must embed the SHA-256 of the X3R-0
   receipt and of this file.
7. **Launcher checks** (follow-ups from X3-2):
   - `--device` defaults to `cuda:0`;
   - the X3-0 precondition must accept only the complete receipt;
   - an X3R-0 receipt check (G0''' pass, views and tokenizer hashes bound) is added, like `jepax3_g0pp.py --check`.
8. **The fresh v8 test split** (§2.3) or the owner's explicit choice to re-use v7. For v8, the core-collision check is re-run against
   all train and val cores, with the A4 drop rule.
9. **Repository rules:** no chained `.eval()`, and no `CUDA_VISIBLE_DEVICES` set at import time.

## 8. What a pass would and would not mean

**A pass would mean:**
- Even when the positives share almost no gates, training on oracle-verified pairs gives an encoder that retrieves the equivalent
  circuit of unseen classes better than training on pairs with the same surface relation but different unitaries (G1').
- The same encoder also does better than every surface statistic we could think of, including which qubits interact (G2').
- In this synthetic regime, that is evidence that the "same world" signal itself, and not the surface, carries the gain.

**A pass would not mean:**
- better circuit or code **generation**: Pass@8 is the separate phase X3-3;
- any transfer to real QuantumLM prompts, or to circuits with more than 5 qubits;
- a confirmation of the Platonic-representation theorem: the regime is finite-sample, and the views are rewrite-based and not
  independent;
- that X3-2 was MET: it stays NOT_MET.

The margin (+0.01) is deliberately modest, as the owner asked (decision of 23 Dec 2026, which also lowered the floor to 0.03 and the no-collapse ratio to 0.4). A pass shows that an effect exists, not that it is large.

**A NOT_MET would mean:** at this scale and budget, oracle equivalence adds nothing measurable over surface-matched wrong-world pairing,
or does not beat interaction counting. It would **not** refute the theorem (limitation 4 of E17 §8).

## 9. Known limitations, declared before the run

1. **Adversarial selection against B2.** The positives are selected to defeat gate-multiset counting. Baselines that were not used in
   the selection (B1, B4, B5) are the honest surface check. A surface feature that none of B1–B5 captures could still help an
   encoder.
2. **A harder task.** On the easy protocol, X3-2's arm A reached R@1 0.17. The surface-hard protocol may put both arms near chance.
   The task can still be solved from text, since interaction counting (B5) reaches 0.173 on val. An encoder near chance therefore
   fails G2', and the verdict is NOT_MET. The floor only stops the A' − C' difference from being read.
3. **The views come from one generator.** Rewrites and transpilations of one source circuit share structure, especially the qubit
   interaction pattern; this is why B5 is included.
4. **The same encoder, budget and seeds as X3-2.** No tuning was done for X3R.
5. **The draft-stage G0''' value.** It was computed before registration, but after the rules were committed, and on validation only.
   The positive-pair supply counts (no R@1) were seen on all three splits before the rules were fixed.

## 10. Amendments

None.

## Owner decisions (23 Dec 2026, before registration)
The owner validated the three open choices: fresh test families (v8), the C' control as defined in §4, and dropping arm B. He asked for
modest thresholds: G1' margin +0.01 (was +0.02), floor 0.03 (was 0.05), no-collapse ratio 0.4 (was 0.5). Unchanged: every CI lower bound
> 0, the surface gate G2' (A' must beat the best surface baseline on the same test split), the sign rule on 3 seeds, and G0''' (≤ 0.30),
which was computed once on validation before this change and is not re-read.

