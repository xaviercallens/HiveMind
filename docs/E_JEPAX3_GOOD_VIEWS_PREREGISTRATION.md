# E17: JEPA-X³ good views on QuantumLM (pre-registration, written 19 Dec 2026, before any run)

Status: **PRE-REGISTERED, NOT RUN.** Nothing in this file has been executed. No GPU or GCP resource is started until the owner says "go" (the improvement loop is paused since 18 Dec). Documentation only: no code, no data, no model was produced for this file.

The file's SHA-256 is recorded in the pull request that adds it and in `ROADMAP.md`. Any later change is an **amendment** at the end of this file, dated, with a reason; the text above it is never edited.

## 1. Why this experiment

Source: Balestriero & LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (arXiv:2610.39302, 29 Oct 2026). Read through the abstract and secondary analyses (the arXiv page was not reachable from our environment).

What the paper shows, and what it does not:

| Claim | Scope | What we take from it |
|---|---|---|
| With good views (two observations of one world state) and a spectral gap, JEPAs trained on different modalities agree up to one orthogonal map | Theorem on a finite world with injective renderings; misalignment bounded otherwise | The design rule: choose positives that the world relates, not corruptions of one object |
| Next-token prediction and masked spans are bad-view JEPAs, they spend directions on nuisance | Theorems 3 and 4 plus text/image experiments | The control arm B |
| 109M text JEPA scores 0.184 mutual 10-NN with DINOv2, above Qwen2.5-72B (0.154) | Alignment benchmark, text of 940M images, positives are LLaVA recaptions | **Not** evidence about code quality or Pass@8 |
| Controlled gap: 0.184 vs 0.111 vs 0.088 (good-view, next-token, bad-view JEPA) at equal encoder and texts | Same corpus | The comparison that matters; the 72B comparison mixes two different situations |
| 42x fewer samples | In samples; 14x in tokens (a good-view sample reads three texts) | Do not quote 42x for our setting |

What the paper does not cover: code, quantum circuits, verifier-in-the-loop generation, a predictor head, scaling good views outside text/image. Whether the effect transfers to our domain is exactly the question of this experiment.

## 2. Corrected starting point (not the headline numbers)

From `docs/roadmap/JEPA_X_MULTI_DOMAIN_ROADMAP_2026.md` §0b (audit 13 to 14 Dec):

- QuantumLM 51.41 is a 5-seed mean of which **15 points are file-presence checks**; the model-dependent part is 36.41. The "lag" of Quantum is therefore partly a measurement artefact. Phase X3-0 below fixes the instrument first.
- SecLM 81.80 is Pass@8 6/8 on **n = 8** tasks. Not informative on its own (loop AUROC CIs reach [0.27, 1.0]). SecLM is **not** used in E17 for this reason. It re-enters only once a deduplicated, N >= 48 patch benchmark exists.
- Run 4 (18 Dec) showed the gain came from 1,000 steps and hybrid pooling, not from the trap negatives (+0.006). So E17 must control for step count and not credit "contrastive structure" without a matched control.

## 3. Hypotheses

- **H1 (main).** An encoder trained on oracle-verified **good views** (two circuits with the same unitary) retrieves the equivalent circuit of an **unseen** unitary class better than the same encoder trained on **bad views** (two corruptions of one circuit), at equal steps and equal tokens.
- **H2 (control).** The gain is not just "more pairing": A beats arm C, the surface-matched wrong-world positives.
- **H3 (rotation).** After one orthogonal map fitted on train classes only (orthogonal Procrustes), the encoder aligns two renderings of the same circuit (OpenQASM text vs Qiskit Python text) on unseen classes better in arm A than in B and C.

H1 and H2 gate the experiment. H3 is secondary and reported whatever the result.

## 4. Design

### 4.1 World and views (no LLM in the loop)

- World state z = a unitary class: an n-qubit circuit (n in 2 to 5) up to global phase, checked by dense matrix comparison, `max|U1 - e^{i phi} U2| < 1e-9`. Clifford members are additionally cross-checked with Stim tableaux.
- Positive views of one class are produced by **deterministic rewrites and transpilations**: Qiskit `transpile` to at least 3 different basis-gate sets and optimization levels 0 to 3, textbook identities (HZH = X, CX-conjugation, SWAP = 3 CX, commuting-gate reordering), and renaming/formatting changes. Every pair is **re-verified by the matrix oracle**; a pair that fails is dropped, never repaired.
- Rewrite-generated views share structure with each other, so they are less independent than two human or two different-model solutions. This is a known limitation (section 8), reported with the result, not hidden.

### 4.2 Weighted positive graph (anti-degeneracy)

Edges, as the review requires a graph that is not the identity:

| Edge | Weight | Rule |
|---|---|---|
| Same unitary class | 1.0 | oracle-verified equivalence |
| Same circuit family (e.g. QFT-n, Grover-n, GHZ-n, a fixed stabilizer code), different class | 0.3 | family label from the generator |
| Anything else | 0 | |

Gate before training (**X3-1 check**): build the train graph, compute its normalized Laplacian and the eigengap delta = mu_k - mu_(k+1) at k = 16. If **delta < 0.05**, or the graph has fewer than 64 connected components of size >= 2, E17 stops as **NOT RUN (degenerate graph)**; nothing is trained.

### 4.3 Arms (same encoder, same optimizer, same steps, same tokens)

| Arm | Positive pairs | Role |
|---|---|---|
| **A, good views** | two verified-equivalent renderings of one class (weight 1.0), family neighbours (weight 0.3) | treatment |
| **B, bad views** | two masked/dropped-span corruptions of **one** rendering | the paper's bad-view control |
| **C, surface-matched** | pairs of **non-equivalent** circuits matched on gate count, depth and qubit number | controls for "any pairing at the same surface statistics" |

- Encoder: BERT-base-class, <= 125M parameters, trained from scratch, identical initialization seed per arm. Anti-collapse: SIGReg as in LeJEPA, same coefficient in all arms. No predictor head (the paper's analysis does not cover one).
- Budget per arm: **fixed number of optimizer steps and fixed total tokens, set by the smallest arm**. Fixed before the run at 6,000 steps, batch 256, max length 512 tokens. Not tuned after seeing results.
- Seeds: **3** per arm (1, 2, 3). Total 9 trainings. Seeds are for stability; the statistical inference below is over **classes**, not seeds.

### 4.4 Data and splits

- At least 2,000 train classes, at least **96 validation classes** (checkpoint selection, one pass) and at least **96 test classes**, each with at least 2 renderings. Splits are by **class and by family-instance**, so no test class shares a rendering or an exact unitary with train.
- Test classes are scored once, after the model is frozen. Validation is the only data used to select anything.
- Test N >= 48 classes is the floor; 96 is the target, giving the bootstrap more power.

### 4.5 Metrics

- **Primary (gating): R@1** of retrieving the other rendering of a test class among all test renderings by cosine on mean-pooled embeddings (chance = 1 / (number of test renderings)).
- Secondary: R@5; MRR; H3 cross-rendering R@1 after Procrustes fitted on train classes; **nuisance probe**: accuracy of a linear probe predicting gate-set and formatting style from the embedding (lower means less nuisance); effective rank (RankMe) of embeddings.
- Not gating, deferred to X3-3: Pass@8 after the 2-turn verifier loop, router accuracy, Q alignment among specialists.

### 4.6 Statistics

- Per arm: mean over the 3 seeds of the per-class hit indicator, then a **bootstrap over test classes** (10,000 resamples, 95% percentile CI). Paired differences (A minus B, A minus C) are bootstrapped on the same resampled classes.
- Seeds are also reported individually. If the per-seed A-minus-B sign is not the same for all 3 seeds, the verdict is downgraded to INCONCLUSIVE whatever the pooled CI says.

## 5. Gates (fixed now)

| Gate | Condition |
|---|---|
| G0 spectral | delta >= 0.05 and >= 64 components of size >= 2 (section 4.2) |
| G1 main | R@1(A) - R@1(B) **>= +0.10** with the 95% CI lower bound **> 0** |
| G2 control | R@1(A) - R@1(C) **>= +0.05** with the 95% CI lower bound **> 0** |
| G3 no collapse | RankMe(A) >= 0.5 x RankMe(B) |
| G4 consistency | the sign of A minus B is positive for all 3 seeds |

- **MET** = G0 to G4 all hold. **NOT_MET** = G0 holds and G1 or G2 fails. **NOT RUN** = G0 fails or the oracle baseline of X3-0 is not in place. **INCONCLUSIVE** = G1 and G2 hold but G3 or G4 fails.
- MET promotes **only** the next phase (X3-3, Pass@8 with the 2-turn loop on one specialist). It does not promote any change to the shipped specialists, the router, or the fusion.
- NOT_MET is published in the same way as MET (receipt, roadmap, lesson). We do not re-run with new settings to chase the gate.

## 6. Phases and what each needs

| Phase | Content | Owner approval | Resources |
|---|---|---|---|
| X3-0 | Replace the 15 file-presence points of the QuantumLM composite by real Qiskit/Stim/QuTiP checks; re-baseline 5-seed mean with N >= 48 | no (CPU) | CPU only |
| X3-1 | Generate classes and views, verify by matrix oracle, build the graph, check G0 | no (CPU) | CPU only |
| X3-2 | Train 3 arms x 3 seeds, score validation once, then test once | **yes ("go")** | T4 Spot, <= 3 h total, >= 4,300 MiB VRAM kept free, delete the VM after |
| X3-3 | Pass@8 with the 2-turn loop, only after MET | separate decision | separate pre-registration |
| X3-4 | INT8 router replacing the :8096 embedder, Q alignment among specialists | separate decision | separate pre-registration |

Cost: within the 150 USD monthly budget (Spot T4, a few hours). Protected directory `/opt/hivemind/t4/` is never touched.

## 7. Policies carried over

- Ad-hoc teacher to student distillation stays frozen (4 Dec). E17 uses no teacher model: views come from rewrite rules and the oracle.
- Honest reporting: no figure is quoted without its receipt, N and CI. The paper's "42x" and "109M beats 72B" are not claims about HiveMind and are not to be repeated as such.
- Receipts go to `artifacts/experiments/E_JEPAX3_GOODVIEWS_*.json`; the HuggingFace and Zenodo publication stays stage-only until tokens are provided.

## 8. Known limitations (declared before the run)

1. **View independence.** Rewrite-based views share structure; the theorem assumes conditionally independent renderings. A positive result shows an effect in this synthetic regime only.
2. **Synthetic domain.** Small circuits (<= 5 qubits). Transfer to real QuantumLM prompts is not tested here.
3. **Alignment is not generation.** E17 measures retrieval and cross-rendering alignment. It does not show better code or circuit generation.
4. **Finite-sample regime.** About 2,000 classes is far below the regime of the theorem; a null result does not refute the theorem, it says it is not useful at this scale for us.
5. **Seeds.** Three seeds bound stability but not the seed variance of the effect; hence G4 and the class-level bootstrap.
6. **Run 4 caution.** Contrastive structure gave +0.006 over control on Lean traps. We expect this experiment may also be NOT_MET.

## 9. Amendments

None.

### Amendment 1 (2026-12-20)

Written by Claude Code at the owner's request ("fait l'amendement pour moi"), after phase X3-1 ran (PR #1224, receipt
`E_JEPAX3_GOODVIEWS_X31_2026-12-20.json`). The line "None." above predates this amendment. The text above this heading is unchanged
(SHA-256 before this amendment: `883e848282498967db6d73157b978fdc318f652fce4e052c4e0286c0f8fef25a`). It needs the owner's review before
the X3-2 "go".

**What was already seen.** X3-1 computed the original G0 on the train graph: 96 components, delta = 1.6e-16 (fails). It also computed a
coarser graph (family key (kind, n)): 16 components, delta = 0.976 (fails the component rule). The quantity G0' defined below has
**not** been computed on any data when this amendment is committed. The family key, k and both thresholds are not changed.

**A1. G0 replaced by G0' (the original cannot be met).** A graph with c connected components has eigenvalue 0 of multiplicity c, so
">= 64 components" forces mu_16 = mu_17 = 0 and delta = 0: the two conditions of section 5 exclude each other. G0' keeps both intents:
- (a) unchanged: at least 64 connected components of size >= 2 in the train rendering graph, family instance = (kind, n, variant) as built in X3-1;
- (b) the eigengap is taken at k = c (the number of components): delta' = mu_(c+1) - mu_c = mu_(c+1), with eigenvalues of the normalized
  Laplacian in ascending order. It equals the smallest algebraic connectivity of any component. Pass if delta' >= 0.05.
- The original delta is still reported. If G0' fails, the verdict is NOT RUN, as before.

**A2. Budget.** Section 4.3 (6,000 steps x 256 x 512 tokens, 9 runs) and section 6 (<= 3 h of T4) contradict each other: X3-1 estimated
about 20 h at 100 % of fp16 peak, 66 h at 30 % (an estimate, not a measurement). The 3 h total stays the binding limit. The encoder
becomes BERT-small class (4 layers, hidden 512, about 30M parameters, from scratch), batch 128, max length 512, **1,500 steps**, same
in all arms and seeds. Estimate: about 15 minutes per run at 30 % of peak, 2.3 h for 9 runs. Before X3-2, a 50-step timing probe of arm A
seed 1 is run on the T4 (not scored). If the projected total for 9 runs exceeds 3.0 h, steps are reduced to the largest multiple of 100
that fits, identically for every arm and seed, with a floor of 1,000. Below the floor: NOT RUN, back to the owner. The probe's numbers
and the chosen step count are written into the X3-2 receipt before any arm is trained.

**A3. Tokenizer and length.** Tokenizer: the Qwen2.5-Coder tokenizer (locally cached). Renderings longer than 512 tokens are **excluded,
never truncated** (truncation breaks the equivalence of positives). Classes left with fewer than 2 renderings are dropped. Counts per
split are reported. If validation or test falls below 96 classes, the verdict is NOT RUN.

**A4. Data rules carried over from X3-1, now fixed.**
- Optimization-level 2/3 renderings with a non-trivial final qubit permutation stay excluded (they fail the dense oracle as rendered); never repaired.
- The val/test core collision (stabilizer-2, variants 6 and 7) is removed by dropping that family instance from **test**.
- Grover on n >= 4 acts on a 3-qubit sub-register (a full multi-controlled Z does not fit in 512 tokens); this is part of the world definition.
- OpenQASM and Qiskit-Python texts of one circuit are two renderings (two nodes).

**A5. Unchanged.** Hypotheses, arms, metrics, statistics, G1 to G4, the X3-0 precondition (X3-2 stays NOT RUN until the X3-0 baseline
exists), seeds, splits by class and family instance, scoring validation once and test once. No other setting may change after G0' is computed.

### Amendment 2 (2026-12-21): a stricter anti-degeneracy gate, G0''

Written by Claude Code at the owner's request ("oui", to drafting it), before any quantity defined here has been computed. Previous SHA-256 of this file:
`68e296bdb566a3c49e4f88a0787a6038c4da713e5f80939f399c3a9b51f0407a`. The text above this heading is unchanged. It needs the owner's review before the X3-2 "go".

**Why.** Amendment 1's G0' passes with delta' = 0.879, but each family component is a complete weighted graph (1.0 within a class, 0.3 across classes), so
its algebraic connectivity is large by construction: G0' only rules out fragmented components. The purpose of an anti-degeneracy gate is different: to
check that the task is not solvable from surface statistics, in which case a retrieval gain of arm A over arms B and C would say little about "good views".

**What is already known.** Nothing about the quantity below has been computed on this data.

**A6. G0'' = G0' AND the surface-baseline condition S.** All of the following are computed on the **validation** split only (never test), with the
renderings left after Amendment 1 (A3, A4):
- *Baseline 1 (character n-grams).* L2-normalised TF-IDF vectors over character 3- to 5-grams of each rendering; cosine retrieval of the other renderings of a query's class among all validation renderings, R@1 as defined in section 4.5 (per-class mean of query hits).
- *Baseline 2 (gate multiset).* The multiset of gate names of each rendering (parsed from the text), L2-normalised counts, same retrieval.
- *Baseline 3 (nuisance only).* The same retrieval using only the language (OpenQASM or Python), the number of qubits and the token length bucket (quartiles of the train split) as a one-hot vector.
- **Condition S:** max(R@1 of baselines 1, 2) **<= 0.70** and R@1 of baseline 3 **<= 0.10**. The first bound leaves at least 0.30 of headroom above what surface statistics already retrieve, so that the G1 margin (+0.10) is reachable and means something; the second excludes nuisance features as a shortcut.
- If S fails the verdict is NOT RUN, as for G0 and G0'. The values, thresholds and splits are not changed afterwards, and no view generation or filter is tuned to pass.
- The three R@1 values are written into the X3-2 receipt whatever the outcome, and reported next to the trained arms.

**A7. Reading of a pass.** G0'' is a necessary condition for an interpretable result, not evidence for the hypothesis. A trained arm A is expected to be compared with the surface baselines too: R@1(A) must exceed the best surface baseline by at least 0.10 for G1 to count as a gain over surface statistics (reported; the gates G1 to G4 of section 5 are unchanged).

**A8. Unchanged.** Everything in Amendment 1 (A1 to A5), hypotheses, arms, statistics, G1 to G4, the X3-0 precondition, seeds and splits.
