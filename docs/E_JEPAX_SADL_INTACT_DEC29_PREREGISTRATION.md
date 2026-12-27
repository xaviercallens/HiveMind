# E-JEPAX-SADL-INTACT-DEC29 : Pré-enregistrement SADL + INTACT (`Guarded-A-CBF`) + Amendement `JEPA-DNA` (`E17-v2` / `X3R-2`) pour l'évolution de JEPA-X (`2026-12-27`, révisé après revue croisée Claude Code)

- **Statut** : **Enregistré, non exécuté (`registered_not_run`)** — `0 MiB` GPU utilisé à la date d'enregistrement (`2026-12-27T18:28:00+00:00`).
- **Ordre d'exécution strict (décision propriétaire 26–27 déc. 2026)** :
  1. **Phase courante (Priorité n° 1 — en cours sur GPU T4)** : terminer la validation en conditions réelles sur GPU T4 de **JEPA-X²**, **GWAYA** (y compris `E-X4-GWAYA-E2E` Bras `S2`) et les boucles. Aucun lancement JEPA-X³/X⁴ ne doit interrompre ou court-circuiter cette validation.
  2. **Phase suivante (à partir du ~29 déc. 2026, `07:00–16:00 UTC`, après « go » explicite du propriétaire)** : exécution étape par étape, sous plafond dur **`<= 6,0 h` GPU total**, des pistes **JEPA-X³ / JEPA-X⁴** ci-dessous (un facteur isolé par bras, règle `LL-2026-12b §3`).
- **Contrat machine scellé** : `artifacts/experiments/PREREG_E_JEPAX_SADL_INTACT_2026-12-29.json` (`config_sha256`: `cc2f633a6e83bbf4e970881b356905f88fdbe6211bf1eed1880293d2758eac34`, figé avant tout run).
- **Règle de discipline** : chaque seuil marqué **PROPOSAL** peut être ajusté par le propriétaire dans un commit antérieur au premier run réel, jamais après (règle `LL-2026-12c §2` & `PREREG_LOOP2.md §7`). Aucun label `agora:t4` n'est posé à l'enregistrement.

---

## 1. Tri épistémique des sources externes (26–27 déc. 2026)

| Source | Statut dans ce protocole | Raison & limites honnêtes |
| :--- | :--- | :--- |
| **SADL** (`arXiv:2611.21596`, `zju3dv/SADL`, MIT, Junhan Sun et al.) | **INCLUS — Piste 1 (Arm B `B>=64`) & Piste 2** | Papier 49 p. + code + checkpoints ; contrainte unilatérale 0-paramètre $S(H,\mathrm{sg}(Z))=[\log(q+\epsilon)-\log(k+\epsilon)]_+^2$ empêchant l'effondrement silencieux de $H$ derrière un projecteur normalisé. Limite : testé sur ViT-Tiny/S avec BatchNorm global `256` sur 4 GPU ; petit batch (`B=32`) a **abaissé** `RankMe(H)` dans `#1302` V1 → l'hypothèse non testée est **`B >= 64` / GradCache**. |
| **INTACT** (`arXiv:2607.26056`, `zju3dv/INTACT-JEPA`, MIT, Junhan Sun et al.) | **INCLUS — Piste 1 (Arm C)** | Papier + code + 72 checkpoints ; prédicteur isomorphe partagé $p_\eta(a_t \mid [z_t, m_t, z_t \odot m_t, A(a_{t-1})])$ avec gradients asymétriques + raffinement local `Guarded A`. Pas de barrière de sécurité physique intrinsèque : couplage obligatoire à notre bouclier CBF non-clamping. |
| **JEPA-DNA** (`arXiv:2602.17162v4`, NVIDIA Digital Bio, 15 oct. 2026) | **INCLUS — Piste 2b (`E17-v2_JEPA_DNA_ABLATION`)** | Papier + code (`NVIDIA-Digital-Bio/JEPA-DNA`) : (1) branche déterministe VICReg ($\mathcal{L}_{\text{var}} + \mathcal{L}_{\text{cov}}$ sans dropout ni masquage, poids partagés, Table 3), (2) dégel en 2 temps (`freeze_encoder_steps`) + *re-masking* latent (`[MASK]` appris) + prédicteur Transformer 4 couches (Table 12), (3) `SGDM (0,9)` vs `AdamW` (Table 13), (4) §5 cite **LeJEPA**. **Garde-fou VRAM (Table 4)** : surcoût mémoire pré-entraînement `1,92×–3,98×`, coût inférence strictement `1,00×`. |
| **360°-JEPA** (`arXiv:2612.22573`, Yao Zhang et al., équipe **distincte**, MIT) | **DIFFÉRÉ — Piste 3 (`DEFERRED`)** | Transport exact de rayons sous rotation $SO(3)$ (1,5 GPU-h) ; confirme que le transport d'invariants géométriques domine le masquage. |
| **INTACT-Zero** (`RoboParty/INTACT-Zero`, 23 déc. 2026) | **EXCLU (`UNVERIFIED_DEMO`)** | Vidéos de démo uniquement : pas de papier, pas de code d'entraînement, pas de poids, pas de taux d'échec, pas d'OOD. **Interdit comme baseline ou preuve de « JEPA résolu ».** |

---

## 2. Questions expérimentales, jeux figés & Bras

### Piste 1 — `E_REACHY_INTACT_SADL_V2` sur `ReachyMiniJEPAWorldModel` (1 jeu figé unique : `36` épisodes grand azimut, `horizon_steps = 8`, 3 seeds `3072, 3073, 3074` → `108` épisodes)
Cible : `src/hivemind/jepa/reachy_mini_jepa.py`. **Arm A est impérativement remesuré dans la même session** sur ces `108` épisodes (plus aucune comparaison avec l'ancien reçu 1-seed `JEPA_REACHY_MINI_V1_CPU_RECEIPT.json` ni avec le pilote 5 pas de `#1302`).

| Bras | Définition | Rôle |
| :--- | :--- | :--- |
| **Arm A (Baseline même session)** | `ReachyMiniJEPAWorldModel` actuel : `pre_norm_sigreg` + MPC latent + bouclier CBF non-clamping, remesuré sur les `36 × 3 = 108` épisodes (`H=8`). | Référence même session |
| **Arm B (`B >= 64` / GradCache + SADL)** | Arm A + SADL unilatéral ($\lambda_S = 0,01$) à **`B >= 64` (ou GradCache)**, testé sous LR nominal et stress `LR × 4`. | Teste la vraie hypothèse non testée après `#1302` V1 |
| **Arm B-small (`B = 16, 32`)** | Même SADL en petit batch `B = 16, 32`. | **Confirmation explicite du négatif petit batch de `#1302` V1** |
| **Arm B-Neg (Contrôle négatif)** | `post_norm_sigreg` **sans** SADL (doit reproduire la baisse de `RankMe(H)`). | Vérifie que la sonde d'effondrement fonctionne |
| **Arm C (`INTACT + Guarded-A-CBF`, `DOP853`, `H=8`)** | Tête isomorphe INTACT + `Guarded A` + bouclier CBF non-clamping évalué sur les mêmes `36 × 3 = 108` épisodes (`H=8`). | **Invariant structurel par construction** : `36/36` CBF par seed (jamais un critère empirique). **Critères empiriques décidables** : erreur de regard `<= Arm A + 2,0°` **et** latence médiane `<= 0,5 × Arm A` |
| **Arm C-Neg (Contrôle négatif)** | `INTACT-Direct` **sans** bouclier CBF non-clamping. | Doit montrer un taux de sécurité strictement inférieur à Arm C |

### Piste 2 — `E_JEPAX4_SADL_DOMAIN_ADDON` (GPU T4, splits non dépensés figés par `task_set_sha256` avant tout run)
- **Jeux d'évaluation obligatoires** (`no_spent_heldout_or_loop1_anchors_reopened: true`, `resampling_unit: "evaluation_item_cluster"`, refus fail-closed de démarrer sans `task_set_sha256` 64-hex figé) :
  - Cibles : `quantum_unspent_val_v4` (`n >= 128`), `security_unspent_val_v1` (`n >= 128`).
  - Non-régression : `lean4_pooled_192_traps_v2` (`n >= 192`), `biolm_unspent_val_v4` (`n >= 128`).
- **Bras** : `D0` (`SIGReg` LayerNorm) vs `D1` (`+ SADL` $\lambda_S = 0,01$) + **`D_base_untrained_same_session_control` obligatoire** (adaptateur inactif dans la même session).

### Piste 2b (Amendement `JEPA-DNA` / `X3R-2`) — `E17-v2_JEPA_DNA_ABLATION`
Constat audité sur T4 : `E17 X3-2` a échoué `G2` (`A - C = -0,002`) **et** `X3R-1` (27 déc. 2026, `E_JEPAX3_X3R1_2026-12-27.json`) a échoué **`NOT_MET`** sur texte brut (`A' = 0,0097` vs comptage de qubits en interaction `B5 = 0,130`, `G3 RankMe = 18,4` non effondré). En conséquence :
- Le split test `v8` de `X3R-1` est **définitivement dépensé et interdit** ; la Piste 2b exige un nouveau split non dépensé (`x3r2_unspent_interaction_graph_split_v9_plus_lean4_192`, `>= 120` classes de circuits avec **graphe d'interaction en entrée** + `128` signatures Lean 4 + `192` pièges poolés, `task_set_sha256` 64-hex obligatoire avant démarrage).
- `tactic_reverse` (`n = 33/classe`, IC `±0,139`) est explicitement classé **rapporté-mais-non-décidé** sauf si un pool non dépensé de `>= 250` paires/classe est gelé avant le run.
- **Invariants de protocole** (hors `kill_criteria`) : ne jamais combiner deux changements non vérifiés sans bras prédécesseur isolé (`LL-2026-12b §3`) ; ne jamais rouvrir un split test dépensé.

---

## 3. Critères décidables de promotion & d'arrêt (`PROPOSAL`)

### Règle statistique unifiée (remplace le bootstrap 3-seeds invalide — alignée `PREREG_LOOP2.md §7`)
Un bootstrap apparié sur 3 graines a une borne à 2,5 % égale à $\min(d_i)$ ($p = 1/8 = 0,125$, jamais significatif à $0,05$). Tous les tests ci-dessous utilisent donc :
1. Un **bootstrap apparié au niveau des items/épisodes/clusters** (`10 000` tirages sur les `n` items figés, unité de ré-échantillonnage nommée) ;
2. Un **seuil d'effet modeste** (`>= +0,03` AUROC / R@1) ;
3. Une **table par graine gagné/perdu/égalité + test du signe exact** (jamais qualifiée de statistiquement significative sur 3 graines seules).

### Porte géométrique discriminante (calibrée sur les vraies mesures T4 Micro-slot 2)
Sur Qwen2.5-Coder-1.5B réel (`128` signatures Lean 4), la base non entraînée obtient déjà `RankMe = 84,51 / 63,36` (donc `RankMe >= 20` ne peut jamais échouer) et le bon adaptateur mesure `6,25 %` de dimensions mortes (donc `0 %` est inatteignable). Les deux seuils sont remplacés par :
- **Contrôle de base non entraîné dans la même session obligatoire** ;
- **`dead_dims_pct <= 15,0 %`** (formule M4.2 centrée : adaptateur `6,25 %` passe, base `45,12 %` échoue par `3×`) ;
- **`normalized_rankme >= 0,80`** (`0,8613` vs `0,6602`) ;
- **Contraste `RankMe(adapter) - RankMe(base même session) >= +10,0`** (écart mesuré `+25,74` / `+18,70`).

### Règle unique de non-régression (Piste 2)
- Une seule règle non contradictoire : borne basse IC 95 % item-level sur `lean4` et `biolm` **`>= -2,0 pts`** (`max_allowed_non_regression_drop_pts: 2.0`).

---

## 4. Plafond dur GPU & garde-fous FinOps GCP pour le 29 décembre 2026

Conformément à `AGENTS.md`, `gcp-cost-autoscaler-ops` et `gpu-receipt-validation` :
- **Nœud GCP Spot** : `socreateai-agora-hermes-node1` (`zone: us-east4-b`, `project: gen-lang-client-0625573011`, `n1-standard-8` + `1× nvidia-tesla-t4`, `--provisioning-model=SPOT`, `0` IP statique réservée).
- **Fenêtre autorisée** : **`2026-12-29T07:00:00+00:00` → `2026-12-29T16:00:00+00:00`** (rien la nuit `17:00–07:00 UTC`).
- **Plafond dur unifié (aligné `#1303`)** :
  - `max_slots = 6` (au plus `2,0 h` par tranche), `per_run_hard_cap_seconds = 1800`, **`hard_stop_total_gpu_hours = 6.0`** (`estimated_max_cost_usd = 1.146 USD` à `0,191 USD/h`, plafond mensuel `150 USD`) ;
  - **`stop_and_report_partial_results_on_cap: true`** : arrêt propre et publication des résultats partiels dès que le plafond est atteint.
- **Auto-stop & champs de reçu vérifiés par V2 (`agy-hivemind`)** : mécanisme `vm_autostop_guard.sh` (timer systemd vérifié via `gcloud compute instances`), champs obligatoires dans tout reçu : `producer_harness`, `verifier_v2_harness`, `cuda_active`, `peak_cuda_allocated_mib`, `min_free_vram_mib >= 4300`, `vm_autostop.autostop_armed`, `vm_autostop.timer_unit`, `vm_autostop.idle_timeout_minutes`, et `receipt_sha256`.
- **Répertoire protégé** : interdiction absolue d'écrire dans `/opt/hivemind/t4/` (dossier de travail : `/var/tmp/hivemind_jepax_dec29`).
