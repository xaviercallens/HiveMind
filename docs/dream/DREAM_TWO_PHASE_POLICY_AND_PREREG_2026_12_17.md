<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# Politique Dream en deux phases & Guide de pre-enregistrement (2026-12-17)

> **Decision proprietaire (2026-12-17) :** le gel du `2026-12-04` contre toute distillation *teacher → student* ad-hoc reste en vigueur. La boucle nocturne Dream (22h–07h) demarre en **Phase A (auto-apprentissage local du *student*)**, et autorise **plus tard** un petit pilote **Phase B (*teacher → student*)** strictement pre-enregistre. Recu scelle : `artifacts/experiments/DREAM_PILOT_PHASE_AB_POLICY_2026-12-17.json`.

## 1. Phase A — Auto-apprentissage verifie par oracle (`self_learn`, activee maintenant)
- **Sources autorisees :** uniquement les traces locales du *student* (`open_weight_t1` / `open_weight_t2`) ou un oracle deterministe a valide la solution (`oracle_verified: true`) et capture l'echec initial distinct (`failed_code != verified_code`). Toute trace `frontier` ou `teacher` est rejetee automatiquement.
- **Controle negatif obligatoire :** chaque run genere en meme temps un bras `treatment` et un bras `shuffled_control` (inversion equilibree 50/50 des labels par cluster, graine fixe).
- **Budget & garde-fous :** `>= 4 300 MiB` VRAM libre sur Tesla T4, `/opt/hivemind/t4/` strictement refuse, `--max-gpu-seconds <= 7200` (partage 50/50 entre les deux bras), fichier `--hold-file` bloquant (code de sortie `2`), mode `--dry-run` par defaut (n'ecrit **jamais** dans `dream_distillation_runs.jsonl`).
- **Porte de promotion (ratchet) :** le modele n'est promu (`PROMOTE`) que si `treatment_ci_low > base_auroc`, `treatment_auroc - control_auroc >= 0.02`, et `0` regression sur le jeu tenu a l'ecart.

### Commandes Phase A
```bash
# 1. Preparation a blanc (CPU, 0 $ GCP, n'altere pas le journal live)
CUDA_VISIBLE_DEVICES="" uv run --no-sync python scripts/run_dream_nocturnal_pilot_t4.py \
  --phase self_learn --domain python --min-pairs 24 \
  --hold-file /tmp/HIVEMIND_DREAM_HOLD

# 2. Execution reelle sur Tesla T4 Spot (apres >= 24 paires verifiees dans le journal)
uv run --no-sync python scripts/run_dream_nocturnal_pilot_t4.py \
  --phase self_learn --domain python --scale 3b --mode simpo --steps 200 \
  --max-gpu-seconds 3600 --hold-file /tmp/HIVEMIND_DREAM_HOLD --execute

# 3. Enregistrement du verdict apres scoring AUROC honnete (PR #1177)
CUDA_VISIBLE_DEVICES="" uv run --no-sync python scripts/run_dream_nocturnal_pilot_t4.py \
  --record-ratchet --run-id <RUN_ID> --phase self_learn --domain python \
  --treatment-auroc <T> --treatment-ci-low <CI_LOW> \
  --base-auroc <BASE> --control-auroc <CTRL> --heldout-regressions 0
```

## 2. Phase B — Petit pilote `teacher → student` (`teacher_student`, plus tard)
- **Prerequis obligatoires (refus automatique sinon) :**
  1. Un recu de reference Phase A deja enregistre (`phase_a_baseline_receipt`).
  2. Un fichier JSON de pre-enregistrement scelle par `prereg_sha256` (`schema: "hivemind.dream.teacher_student_prereg/1"`, `owner_approved: true`, `kill_criteria` non vide).
  3. Le drapeau explicite `--owner-approved-pilot`.
- **Plafonds durs (non depassables) :** `max_pairs <= 250`, `max_teacher_ratio <= 0.50` (ancre *student* obligatoire : s'il y a `0` trace *student*, `0` trace *teacher* est retenue), et **100 %** des traces *teacher* doivent etre `oracle_verified: true`.

## 3. Planification nocturne optionnelle (desactivee par defaut)
```bash
# Dry-run automatique a 23h00 (remplacer par --execute uniquement apres validation manuelle)
0 23 * * * cd ~/HiveMind && uv run --no-sync python scripts/run_dream_nocturnal_pilot_t4.py --phase self_learn --domain python --hold-file ~/HIVEMIND_DREAM_HOLD >> /tmp/dream_pilot.log 2>&1
```
