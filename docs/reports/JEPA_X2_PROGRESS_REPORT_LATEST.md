<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# Rapport de progres HiveMind & JEPA-X² (2026-12-17T11:49:20+00:00)

> **Empreinte SHA-256 :** `39e52dc93807e23d...` · **Source :** uniquement des recus reellement enregistres dans le depot (aucun chiffre invente).

## 1. En mots simples : ce qui a bien marche
- **GWAYA-Lite 1.5B (code Python, 257 tests MBPP) :** passe de `64.59%` a **`73.15%`** (`+22` problemes gagnes, **`0`** perdus, precision de la porte `92.61%`).
- **GWAYA-Lite 3B (code Python, 257 tests MBPP) :** passe de `72.76%` a **`80.16%`** (`+19` problemes gagnes, **`0`** perdus, precision de la porte `92.79%`).
- **GWAYA-Lite 7B (code Python, 257 tests MBPP) :** passe de `81.71%` a **`85.60%`** (`+10` problemes gagnes, **`0`** perdus, precision de la porte `94.83%`).
- **SecLM 7B (securite CVE, 145 paires propres) :** AUROC **`0.9257`** (> 92 %, objectif mature > 90 % atteint).
- **PhysLM 7B (physique, moyenne 5 graines) :** **`87.16%`** (porte >= 85 % atteinte ; attention, evalue sur les 8 taches d'origine).
- **Entrainement de nuit NIGHT-MOE-1 (`exoplanet`) :** **`+48.67 pt`** par rapport au controle (gain reel et valide).
- **Entrainement de nuit NIGHT-MOE-1 (`stars`) :** **`+58.68 pt`** par rapport au controle (gain reel et valide).

## 2. Ce qui n'a pas marche (ou reste a debloquer)
- **Run 3 LeanLM (192 pieges non vus) :** `0.6375` (controle) vs `0.6367` (traitement) — **pas de gain global**. Pourquoi ? Le modele fait la moyenne des mots sans regarder l'ordre, donc quand on inverse deux lignes de preuve (`tactic_reverse`), il est a **`0.4931`** (pile ou face). De plus, 400 pas etaient trop courts (la courbe montait encore).
- **NIGHT-MOE-1 (`cyber`) :** **`NO_GAIN`** (pas d'amelioration reelle par rapport au modele de base — `own-pack change vs base +0.0100 (p=0.38331)`).
- **NIGHT-MOE-1 (`maths`) :** **`NO_GAIN`** (pas d'amelioration reelle par rapport au modele de base — `generative task: own-pack vs base -0.0700 (p=0.07039); delta vs cross-domain control +0.7150`).
- **Rust / Bio / Quantum (AUROC honnete) :** encore en cours d'integration dans `main` (PR #1180 ouverte pour Rust R0 et Quantum/Bio).

## 3. Part Local / Open-Weights vs Frontier
- **Statut live :** **non encore mesure en production** (`0` evenement dans le journal `artifacts/telemetry/openweight_cascade_events.jsonl`).
- **Repere factuel (tests E16 sur T4, MBPP n=257) :** GWAYA-Lite resout localement **`73.15%` (1.5B)**, **`80.16%` (3B)** et **`85.60%` (7B)** ; les **`~14 a 27%`** restants devraient escalader vers le frontier.
- **Entrainements / benchmarks :** **100 %** en local / open-weights (Tesla T4 Spot). **Orchestration / code des PRs :** modeles **frontier** (Claude Code / Antigravity).

## 4. La distillation pendant la periode Dream la nuit
- **Statut actuel :** **NON active en boucle automatique** (`NOT_WIRED_AUTOMATICALLY`).
- La distillation nocturne Dream n'est pas encore branchee en boucle automatique : `scripts/dream_phase_plan.py` est en mode `--dry-run` uniquement et la distillation teacher->student est gelee par decision proprietaire du 2026-12-04.
- Les vrais runs nocturnes passes (`NIGHT-MOE-1`) etaient du **QLoRA supervise** (pas de distillation d'un gros modele professeur vers un petit modele).

## 5. Propositions d'amelioration auto-recursives (prochaines PRs)
- **[P1] `PROP-P1-CASCADE-TELEMETRY` — Brancher le compteur local / open-weights vs frontier en live**
  - *Pourquoi :* Aujourd'hui on ne peut pas voir le vrai pourcentage de taches resolues en local par rapport aux modeles frontier payants car le journal est vide.
  - *Action :* Appeler `scripts/log_openweight_cascade_event.py` a la fin de chaque appel GWAYA-Lite et routeur JEPA-X^2.
- **[P2] `PROP-P2-DREAM-SELF-DISTILL-PILOT` — Activer un pilote Dream nocturne (22h-07h) en auto-apprentissage verifie par oracle** *(approbation proprietaire requise)*
  - *Pourquoi :* La distillation la nuit ne tourne pas encore toute seule. Avant d'utiliser un modele professeur externe, on peut entrainer le modele local uniquement sur ses propres solutions validees par de vrais tests pendant la journee.
  - *Action :* Exporter les traces validees via `log_openweight_cascade_event.py --export-dream-dir` puis lancer `train_jepa_x2_nearmiss_dpo_t4.py` avec controle melange obligatoire.
- **[P1] `PROP-P3-RUN4-ORDER-POOLING` — Executer Run 4 (pooling sensible a l'ordre) sur la Tesla T4**
  - *Pourquoi :* Sur Run 3, le score sur les preuves inversees est de 0.493 (quasi hasard) parce que le modele fait la moyenne de tous les mots sans regarder leur ordre.
  - *Action :* Lancer `scripts/run_jepa_leanlm_run4_order_sensitive_t4.py --pool-mode mean_last_hybrid --steps 1000 --trap-neg-ratio 0.5` (PR #1177).
- **[P1] `PROP-P4-EXPANDED-B2-AND-DPO-REWARD` — Passer sur les banques B2 (24 Verus + 24 Quantum) et l'objectif DPO intra-cluster**
  - *Pourquoi :* Avec seulement 8 taches de test, les marges d'erreur sont tres larges et le score brut par mot penalise les vraies solutions. L'objectif DPO normalise a donne +14 points d'AUROC en plus sur Run 3.
  - *Action :* Fusionner PR #1181 et PR #1182 puis scorer la recompense DPO normalisee avec bootstrap par cluster.
