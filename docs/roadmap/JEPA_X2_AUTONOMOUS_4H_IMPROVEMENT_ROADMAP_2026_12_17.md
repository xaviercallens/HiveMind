<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# Roadmap Auto-Recursive JEPA-X² & Dream (2026-12-17)

> **Note de gouvernance :** ce document complete la feuille de route sans modifier le fichier protege `ROADMAP.md`. Chaque amelioration ci-dessous decoule directement de mesures reelles committees dans `artifacts/experiments/`.

## 1. Etat reel de la boucle (en mots simples)

1. **Part Local / Open-Weights vs Frontier :**
   - Les entrainements et benchmarks tournent **100 % en local / open-weights** (Tesla T4 Spot).
   - Le pilotage des PRs et le code d'ingenierie passent par des modeles **frontier** (Claude Code / Antigravity).
   - Le compteur `OpenWeightSplitTracker` (PR `#1179`) existe mais n'avait pas encore d'appelant en production ; `scripts/log_openweight_cascade_event.py` permet desormais d'enregistrer chaque tache et d'afficher le vrai ratio toutes les 4 heures.
   - Repere deja mesure (**E16**, 257 tests MBPP) : **GWAYA-Lite** resout localement **`73.15%` (1.5B)**, **`80.16%` (3B)** et **`85.60%` (7B)** sans aucune regression (`0` perdu).
2. **Distillation nocturne Dream :**
   - **Pas encore active automatiquement :** `scripts/dream_phase_plan.py` est en mode `--dry-run` uniquement, et la distillation *teacher → student* est **gelee par decision proprietaire du `2026-12-04`** (`JEPA_X_V2_TARGET_GOALS.json`).
   - Les vrais runs nocturnes passes (`NIGHT-MOE-1`) etaient du **QLoRA supervise** : **`+48.7 pt`** sur `exoplanet` et **`+58.7 pt`** sur `stars` (`VALID`), mais **`NO_GAIN`** sur `cyber` et `maths`.

## 2. Boucle d'amelioration auto-recursive (toutes les 4 heures)

```text
[T4 Spot / CPU] -> recus SHA-256 + journal openweight_cascade_events.jsonl
        |
        v  (toutes les 4 h, 0 $ GCP)
scripts/generate_4h_jepa_x2_progress_report.py
        |
        +-> docs/reports/JEPA_X2_PROGRESS_REPORT_LATEST.md (mots simples FR)
        +-> artifacts/reports/JEPA_X2_4H_STATUS_LATEST.json (propositions P1..P4)
        |
        v
PRs auto-recursives cibles (toujours revues, jamais d'auto-merge aveugle)
```

Activation `cron` (toutes les 4 h sur votre poste ou la VM T4, **0 $** de cout GPU) :
```bash
0 */4 * * * cd ~/HiveMind && CUDA_VISIBLE_DEVICES="" uv run --no-sync python scripts/generate_4h_jepa_x2_progress_report.py >> /tmp/jepa_x2_4h_report.log 2>&1
```

## 3. Propositions d'amelioration priorisees (P1 → P4)

| Priorite | Proposition | PR / Statut | Gain attendu (realiste) | Approbation requise |
| :---: | :--- | :--- | :--- | :---: |
| **P1** | **Run 4 pooling sensible a l'ordre** (`mean_last_hybrid`, 1000 pas, ratio negatifs 0.5) | PR `#1177` (a fusionner + lancer T4) | Corriger `tactic_reverse` (`0.493 -> >= 0.62–0.75`) et limiter la baisse CVE (`-0.04 -> <= 0.02`) | Non |
| **P1** | **Banques etendues B2** (`24` Verus + `24` Quantum NumPy, `12 val + 12 test`) | PR `#1181` (a fusionner + confirmer Verus Z3) | Sortir Rust de 8 taches (`8 -> 32` clusters) et Quantum de `23` positifs (`< 24` regle) | Non |
| **P1** | **Objectif DPO/SimPO intra-cluster** + scoring par recompense normalisee (`log pi - log ref`) | PR `#1182` (a fusionner + lancer T4) | Reproduire l'ecart `+0.14` observe entre `raw_logp` (`0.734`) et `norm_dpo_reward` (`0.875`) | Non |
| **P1** | **Journalisation live local/open-weights vs frontier** | Cette PR (`log_openweight_cascade_event.py`) | Mesurer le vrai `% local` vs `% frontier` sur chaque vague | Non |
| **P2** | **Pilote Dream nocturne verifie par oracle** (22h–07h, auto-apprentissage sans teacher externe) | Prochaine PR apres 100+ traces dans le journal | Recycler les erreurs corrigees de la journee en DPO/SimPO la nuit (avec controle melange) | **Oui** si distillation *teacher→student* (levee du gel `2026-12-04`) |
| **P3** | **GWAYA-RFT v2 3B/7B** sur paires non-stub | PR `#1182` (`train_gwaya_rft_v2_t4.py`) | Pousser `GWAYA-Lite 7B` MBPP de `85.6%` vers **`>= 90.0%`** (`0` regression) | Non |
| **P4** | **Integration `OpenWeightSplitTracker` dans `hivemind-openrouter`** | Prochaine PR | Mesure continue sur Cloud Run + baisse mesurable des appels frontier | Non |
