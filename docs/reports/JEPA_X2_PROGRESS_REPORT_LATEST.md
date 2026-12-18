<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# Rapport de progres HiveMind & JEPA-X² (2026-12-18T05:23:19+00:00)

> **Empreinte SHA-256 :** `41df84a78e9e36f1...` · **Source :** uniquement des recus reellement enregistres dans le depot (aucun chiffre invente).

## 1. En mots simples : ce qui a bien marche
- **GWAYA-Lite 1.5B (code Python, 257 tests MBPP) :** passe de `64.59%` a **`73.15%`** (`+22` problemes gagnes, **`0`** perdus, precision de la porte `92.61%`).
- **GWAYA-Lite 3B (code Python, 257 tests MBPP) :** passe de `72.76%` a **`80.16%`** (`+19` problemes gagnes, **`0`** perdus, precision de la porte `92.79%`).
- **GWAYA-Lite 7B (code Python, 257 tests MBPP) :** passe de `81.71%` a **`85.60%`** (`+10` problemes gagnes, **`0`** perdus, precision de la porte `94.83%`).
- **Enseignement GWAYA E15 (post-traitement vs RFT sur 1.5B, n=257) :** la boucle deterministe apporte **`+7.00 pt`** (`p=4.01e-05`), contre seulement `+0.78 pt` (`p=0.851`, non significatif) pour le re-entrainement RFT seul — le post-traitement domine. Les 4 briques GWAYA (`Math PoT` + `A17 test-depth` + `Lean 4.33 kernel replay` + `sandbox bwrap` + `/v2/jepa-x2/gwaya/verify`) sont fusionnees dans `main` (PR `#1190`, `#1193`, `#1195`, `#1196`).
- **Verrouillage formel Lean 4.33 (`#1189`, `#1197`) :** **`17` theoremes Qubits de Chat / FPGA** (`0 sorry`, `10000` formes d'onde FPGA bit-exactes a `91.58 ns`, `-53.33%` etats magiques `< 1e-12`, `-50.0%` qubits LDPC `[40, 4, 20]`) + **`15` theoremes Tier-A Document de pont** (`FrustrationDominanceAndPruningCert.lean`, dominance Leech `s=14` et `s=13.5`, non-forme-propre Niemeier, elagage JEPA certifie, `0 sorry`, `0 native_decide`).
- **SecLM 7B (securite CVE, 145 paires propres) :** AUROC **`0.9257`** (> 92 %, objectif mature > 90 % atteint).
- **PhysLM 7B (physique, moyenne 5 graines) :** **`87.16%`** (porte >= 85 % atteinte ; attention, evalue sur les 8 taches d'origine).
- **Entrainement de nuit NIGHT-MOE-1 (`exoplanet`) :** **`+48.67 pt`** par rapport au controle (gain reel et valide).
- **Entrainement de nuit NIGHT-MOE-1 (`stars`) :** **`+58.68 pt`** par rapport au controle (gain reel et valide).

## 2. Ce qui n'a pas marche (ou reste a debloquer)
- **BioLM Amendement B2 sur Tesla T4 (PR `#1194`, `14682.0 s` GPU) :** **`NOT_MET`** — aucune iteration n'a battu `v2` sur les 12 taches de validation (`val_composite` `65.56` -> `62.11`, `selected_iteration=0`, arret : `gpu budget reached before iteration 2` ; rescore 5 graines **`85.73`** vs cible `>= 94.0`).
- **Run 3 LeanLM (192 pieges non vus) :** `0.6375` (controle) vs `0.6367` (traitement) — **pas de gain global**. Pourquoi ? Le modele fait la moyenne des mots sans regarder l'ordre, donc quand on inverse deux lignes de preuve (`tactic_reverse`), il est a **`0.4931`** (pile ou face). Le correctif Run 4 + isolation des checkpoints est pret dans `main` (PR #1177 + #1187 + file Vague 2 #1196), en attente d'execution T4.
- **NIGHT-MOE-1 (`cyber`) :** **`NO_GAIN`** (pas d'amelioration reelle par rapport au modele de base — `own-pack change vs base +0.0100 (p=0.38331)`).
- **NIGHT-MOE-1 (`maths`) :** **`NO_GAIN`** (pas d'amelioration reelle par rapport au modele de base — `generative task: own-pack vs base -0.0700 (p=0.07039); delta vs cross-domain control +0.7150`).
- **AUROC honnete R0 `bio` (`E_JEPAX2_BIO_R0_HONEST_AUROC_2026-12-17.json`, `n=48` sur `8` taches) :** base `0.6059` -> ckpt **`0.6615`** (`Δ = +0.0556`, IC 95 % `[-0.0202, +0.1246]`, pas de gain significatif (IC coupe 0)).
- **AUROC honnete R0 `quantum` (`E_JEPAX2_QUANTUM_R0_HONEST_AUROC_2026-12-17.json`, `n=50` sur `8` taches) :** base `0.7343` -> ckpt **`0.7311`** (`Δ = -0.0032`, IC 95 % `[-0.0345, +0.0341]`, pas de gain significatif (IC coupe 0) — **sous-puissant (`oracle_pass < 24`)**).
- **AUROC honnete R0 `rust_verus` (`E_JEPAX2_RUST_R0_HONEST_AUROC_2026-12-17.json`, `n=63` sur `8` taches) :** base `0.7535` -> ckpt **`0.7333`** (`Δ = -0.0202`, IC 95 % `[-0.0978, +0.0263]`, pas de gain significatif (IC coupe 0)).

## 3. Part Local / Open-Weights vs Frontier
- **Statut live :** **code branche (`#1185`), mais `0` evenement enregistre** dans `artifacts/telemetry/openweight_cascade_events.jsonl` (activer `--cascade-log` en production).
- **Repere factuel (tests E16 sur T4, MBPP n=257) :** GWAYA-Lite resout localement **`73.15%` (1.5B)**, **`80.16%` (3B)** et **`85.60%` (7B)** ; les **`~14 a 27%`** restants devraient escalader vers le frontier.
- **Entrainements / benchmarks :** **100 %** en local / open-weights (Tesla T4 Spot). **Orchestration / code des PRs :** modeles **frontier** (Claude Code / Antigravity).

## 4. La distillation pendant la periode Dream la nuit
- **Statut actuel :** **Aucun run live encore enregistre** (`NOT_WIRED_AUTOMATICALLY`).
- Politique Dream 2 phases autorisee (PR #1186) : Phase A (auto-apprentissage student verifie par oracle, >= 24 paires locales) prete via `scripts/run_dream_nocturnal_pilot_t4.py`, Phase B (pilote teacher->student <= 250 paires / <= 50%) soumise a pre-enregistrement SHA-256 ; aucun run live enregistre a ce stade.
- Les vrais runs nocturnes passes (`NIGHT-MOE-1`) etaient du **QLoRA supervise** (pas de distillation d'un gros modele professeur vers un petit modele).

## 5. Propositions d'amelioration auto-recursives (prochaines etapes)
- **[P1] `PROP-P1-CASCADE-TELEMETRY` — Activer la journalisation live local / open-weights vs frontier en production**
  - *Pourquoi :* Le code de mesure live est deja fusionne (PR #1185 : `--cascade-log` sur GWAYA-Lite, `POST /v2/jepa-x2/cascade/record` et `POST /v2/jepa-x2/gwaya/verify` PR #1195), mais 0 evenement reel n'a encore ete enregistre dans le journal.
  - *Action :* Lancer GWAYA-Lite avec `--cascade-log` et consulter `GET /v2/jepa-x2/cascade/summary` pour mesurer le vrai ratio local vs frontier.
- **[P2] `PROP-P2-DREAM-SELF-DISTILL-PILOT` — Lancer le premier run Dream Phase A (auto-apprentissage student verifie par oracle)**
  - *Pourquoi :* La politique 2 phases est scellee et fusionnee (PR #1186). Des que >= 24 traces locales verifiees par oracle sont collectees, Phase A entraine l'etudiant sur ses propres reussites avec controle melange obligatoire (Phase B teacher->student reste encadree <= 250 paires).
  - *Action :* Exporter les traces via `log_openweight_cascade_event.py --export-dream-dir` puis lancer `scripts/run_dream_nocturnal_pilot_t4.py --phase self_learn` (dry-run puis live).
- **[P1] `PROP-P3-RUN4-ORDER-POOLING` — Executer la file T4 Spot Vague 2 (`Run 4` + `Rust/Bio/Quantum DPO`) et le bench CPU Oncologie**
  - *Pourquoi :* Sur Run 3, le score sur les preuves inversees est de 0.493 (quasi hasard) parce que le modele fait la moyenne des mots sans regarder l'ordre. La file T4 Spot Vague 2 (`T4_jepa_x2_wave2_run4_b2_dpo_queue.json`, PR #1196) et le bench CPU Oncologie (PR #1192) sont prets dans `main`.
  - *Action :* Lancer `python3 scripts/run_t4_benchmark_queue.py --queue artifacts/experiments/T4_jepa_x2_wave2_run4_b2_dpo_queue.json --hours 4.0` et sur CPU `scripts/run_jepa_leanlm_oncology_bench.py`.
- **[P1] `PROP-P4-EXPANDED-B2-AND-DPO-REWARD` — Analyser l'echec BioLM B2 it1 (budget GPU atteint) et passer en DPO intra-cluster rapide**
  - *Pourquoi :* Le run nocturne BioLM B2 (PR #1194) a consomme 4,08 h pour une seule iteration (`val_composite 65.56 -> 62.11`, `NOT_MET`, 5-graines `85.73` vs cible `94.0`). L'entrainement direct `norm_dpo` sur candidats pre-generes (`train_jepa_x2_nearmiss_dpo_t4.py`) evite le cout d'echantillonnage en ligne.
  - *Action :* Executer les etapes 4-6 de `T4_jepa_x2_wave2_run4_b2_dpo_queue.json` puis scorer avec `score_jepa_x2_honest_auroc.py`.
- **[P2] `PROP-P5-HONEST-ZENODO-HF-PUBLISH` — Publier le lot de progres honnete JEPA-X^2 & GWAYA sur Zenodo et Hugging Face**
  - *Pourquoi :* L'assembleur fail-closed `scripts/publish_jepa_x2_gwaya_progress.py` integre desormais les recus R0 Rust/Bio/Quantum (#1180), BioLM B2 NOT_MET (#1194), et les 4 portes GWAYA (#1190, #1193, #1196). Des que `ZENODO_TOKEN`/`HF_TOKEN` sont fournis, on publie les scores reels et les resultats nuls sans sur-vendre.
  - *Action :* Executer `scripts/publish_jepa_x2_gwaya_progress.py --version <v> --publish-zenodo --publish-hf`.
