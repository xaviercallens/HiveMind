<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# Roadmap Auto-Recursive JEPA-X² & Dream (2026-12-17)

> **Note de gouvernance :** ce document complete la feuille de route sans modifier le fichier protege `ROADMAP.md`. Chaque amelioration ci-dessous decoule directement de mesures reelles committees dans `artifacts/experiments/`.

## 1. Etat reel de la boucle (en mots simples)

1. **Part Local / Open-Weights vs Frontier :**
   - Les entrainements et benchmarks tournent **100 % en local / open-weights** (Tesla T4 Spot).
   - Le pilotage des PRs et le code d'ingenierie passent par des modeles **frontier** (Claude Code / Antigravity).
   - La telemetrie live (`OpenWeightSplitTracker` + `scripts/log_openweight_cascade_event.py` + option `--cascade-log` sur `scripts/gwaya_lite.py` + endpoints `/v2/jepa-x2/cascade/*`) est **fusionnee (`#1184`, `#1185`)** ; il reste a l'activer sur les runs de production pour sortir du `0` evenement.
   - Reperes deja mesures (**E15/E16**, 257 tests MBPP) : **GWAYA-Lite** resout localement **`73.15%` (1.5B)**, **`80.16%` (3B)** et **`85.60%` (7B)** sans aucune regression (`0` perdu), et E15 montre que le **post-traitement deterministe** (`+7.00 pt`, `p=4.01e-5`) domine le re-entrainement RFT seul (`+0.78 pt`, `p=0.851`).
2. **Distillation nocturne Dream (politique 2 phases scellee, `#1186`) :**
   - **Phase A (`self_learn`, autorisee le `2026-12-17`) :** auto-apprentissage student sur traces locales verifiees par oracle uniquement (`>= 24` paires, controle melange 50/50 obligatoire, zero teacher/frontier), pilote pret dans `scripts/run_dream_nocturnal_pilot_t4.py` (`--dry-run` par defaut).
   - **Phase B (`teacher_student`, encadree) :** gel ad-hoc du `2026-12-04` maintenu ; petit pilote autorise ulterieurement uniquement apres recu baseline Phase A, pre-enregistrement SHA-256, plafond strict `<= 250` paires / `<= 50%` teacher, et drapeau explicite `--owner-approved`.
   - Aucun run live n'est encore enregistre dans `dream_distillation_runs.jsonl`. Les vrais runs nocturnes passes (`NIGHT-MOE-1`) etaient du **QLoRA supervise** : **`+48.7 pt`** sur `exoplanet` et **`+58.7 pt`** sur `stars` (`VALID`), mais **`NO_GAIN`** sur `cyber` et `maths`.
3. **Verrouillage formel & publication honnete (`#1188`, `#1189`) :**
   - Audit GWAYA `v3.4–v3.13.1` + assembleur fail-closed Zenodo / Hugging Face (`scripts/publish_jepa_x2_gwaya_progress.py`) fusionnes (`#1188`, staging local en attendant `ZENODO_TOKEN` / `HF_TOKEN`).
   - Demonstration pragmatique Qubits de Chat / FPGA / Lean 4 (`17` theoremes Lean 4 `4.33.0-rc2` `0 sorry`, `10 000` formes d'onde FPGA bit-exactes a `91.58 ns`, distillation `< 1e-12`, LDPC `[40, 4, 20]`) fusionnee (`#1189`).

## 2. Boucle d'amelioration auto-recursive (toutes les 4 heures)

```text
[T4 Spot / CPU] -> recus SHA-256 + journal openweight_cascade_events.jsonl
        |
        v  (toutes les 4 h, 0 USD GCP)
scripts/generate_4h_jepa_x2_progress_report.py
        |
        +-> docs/reports/JEPA_X2_PROGRESS_REPORT_LATEST.md (mots simples FR)
        +-> artifacts/reports/JEPA_X2_4H_STATUS_LATEST.json (propositions P1..P5)
        |
        v
PRs auto-recursives cibles (toujours revues, jamais d'auto-merge aveugle)
```

Activation `cron` (toutes les 4 h sur votre poste ou la VM T4, **0 USD** de cout GPU) :
```bash
0 */4 * * * cd ~/HiveMind && CUDA_VISIBLE_DEVICES="" uv run --no-sync python scripts/generate_4h_jepa_x2_progress_report.py >> /tmp/jepa_x2_4h_report.log 2>&1
```

## 3. Etat des livrables et prochaines priorites (P1 → P4)

| Priorite | Chantier | PR / Statut | Gain attendu (realiste) | Approbation requise |
| :---: | :--- | :--- | :--- | :---: |
| **Fait** | **Run 4 pooling sensible a l'ordre** + correctifs pre-vol T4 | PR `#1177` + `#1187` (**FUSIONNEES**) | Pret a executer sur T4 (`tactic_reverse 0.493 -> >= 0.62–0.75`, isolation checkpoints) | Non |
| **Fait** | **Banques etendues B2** (`24` Verus, `24` Quantum, `36` BioLM Oncology) + **DPO intra-cluster** + **Recus R0 honnetes** | PR `#1180`, `#1181`, `#1182`, `#1183`, `#1187` (**FUSIONNEES**) | R0 etabli (`Rust -0.020`, `Bio +0.056 ns`, `Quantum -0.003` sous-puissant `23<24`) ; pret pour campagne B2 + DPO T4 | Non |
| **Fait** | **Telemetrie live cascade** + **Politique Dream 2 phases** + **Publication honnete** + **Demo Cat/FPGA Lean 4** | PR `#1184`, `#1185`, `#1186`, `#1188`, `#1189`, `#1191` (**FUSIONNEES**) | Mesure live prete, Dream Phase A autorisee, bundle Zenodo/HF pret, `17` thms Lean 4 `0 sorry` | Non |
| **Fait** | **3 portes deterministes GWAYA + sandbox `bwrap` + `/v2/jepa-x2/gwaya/verify`** + **bench CPU Oncologie 168 taches** + **15 thms Tier-A Document de pont** | PR `#1190`, `#1192`, `#1193`, `#1195`, `#1196`, `#1197` (**FUSIONNEES**) | `4/4` leviers de l'audit GWAYA dans `main`, file T4 Vague 2 prete, `32` thms Lean 4.33 `0 sorry` | Non |
| **Fait** | **Run nocturne BioLM Amendement B2 sur T4** (`E_JEPAX_BQ_B2_*`) | PR `#1194` (**FUSIONNEE**) | **`NOT_MET`** (`val 65.56 -> 62.11`, budget GPU 4,08 h atteint avant it2, rescore 5 graines `85.73` vs `94.0`) — motive le `norm_dpo` hors-ligne | Non |
| **Fait** | **Cablage `bwrap` valide en CI Ubuntu + jeux B2 scelles CPU Quantum/BioLM** | PR `#1198` + `#1199` (**FUSIONNEES**) | `bwrap` actif sur Lean 4.33 & Math PoT ; Quantum B2 `114` paires (`79/35`) et Bio Oncologie B2 `131` paires (`83/48`) scelles | Non |
| **Fait** | **Run 4 LeanLM pooling sensible a l'ordre sur Tesla T4** (`E_JEPAX_RUN4_ORDER_SENSITIVE_*`) | PR `#1200` (**FUSIONNEE**) | Bond `0.638 -> 0.704` (`swap_nearest 0.789`, CVE `norm_dpo 0.9188 / 97.0%`, 0 oubli) ; porte `NOT_MET` (`<0.72`, `tactic_reverse 0.553 < 0.65`, `+0.006` vs controle), Noel partiellement atteint | Non |
| **P1** | **API `/v2/jepa-x2/gwaya/sandbox-status` + `require_bwrap` unifie** + mise a jour file Vague 2B & rapport 4h/Zenodo | Cette PR (`feat/gwaya-sandbox-api-and-run4-wave2-refresh`) | Exposition sandbox en lecture seule + `require_bwrap` sur tous les endpoints GWAYA + file T4 branchee sur les jeux B2 scelles (`#1199`) | Non |
| **P1** | **Execution Tesla T4 Spot Vague 2B & CPU** : `T4_jepa_x2_wave2_run4_b2_dpo_queue.json` (B2 R0 + `norm_dpo` Rust/Bio/Quantum) + bench CPU Oncologie 168 taches | A lancer sur `socreateai-agora-hermes-node1` | Recolter les recus B2 R0 et `norm_dpo` Rust/Bio/Quantum + `E_JEPA_LEANLM_ONCOLOGY_*.json` | Non |
| **P1** | **Activation live `--cascade-log`** sur GWAYA-Lite et serveur JEPA-X² (`POST /v2/jepa-x2/gwaya/verify`) | Ops (code deja dans `main` via `#1185` + `#1195`) | Remplacer le `0` evenement par le vrai `% local` vs `% frontier` | Non |
| **P2** | **Premier run Dream Phase A (`self_learn`)** une fois `>= 24` traces validees collectees | Ops (`scripts/run_dream_nocturnal_pilot_t4.py`, `#1186`) | Recycler les reparations validees de la journee (controle melange 50/50 obligatoire) | Non (Phase A) / **Oui** (Phase B) |
| **P2** | **Publication Zenodo & Hugging Face** du lot de progres honnete (`Run 4 + R0 + BioLM B2 NOT_MET + B2 scelles + E15/E16 + Cat/FPGA + Bridge Lean 4`) | Ops (`scripts/publish_jepa_x2_gwaya_progress.py`, `#1188` + `#1195`) | Publier scores reels + resultats nuls des reception des tokens `ZENODO_TOKEN`/`HF_TOKEN` | Non |
