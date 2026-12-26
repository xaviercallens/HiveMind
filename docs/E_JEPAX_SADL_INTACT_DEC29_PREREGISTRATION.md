# E-JEPAX-SADL-INTACT-DEC29 : Pré-enregistrement SADL + INTACT (`Guarded-A-CBF`) + Amendement `JEPA-DNA` (`E17-v2`) pour l'évolution de JEPA-X (2026-12-26)

- **Statut** : **Enregistré, non exécuté (`registered_not_run`)** — `0 MiB` GPU utilisé à la date d'enregistrement (`2026-12-26`).
- **Ordre d'exécution strict (décision propriétaire 26 déc. 2026)** :
  1. **Phase courante (Priorité n° 1 — en cours sur GPU T4)** : terminer la validation en conditions réelles sur GPU T4 de **JEPA-X²**, **GWAYA** et les boucles. Aucun lancement JEPA-X³/X⁴ ne doit interrompre ou court-circuiter cette validation.
  2. **Phase suivante (à partir du ~29 déc. 2026, `07:00–16:00 UTC`, après « go » explicite du propriétaire)** : exécution étape par étape, en mode **vérification et prototypage pré-enregistré**, des pistes **JEPA-X³ / JEPA-X⁴** ci-dessous (un facteur isolé par bras, règle `LL-2026-12b §3`).
- **Contrat machine scellé** : `artifacts/experiments/PREREG_E_JEPAX_SADL_INTACT_2026-12-29.json` (`config_sha256` figé avant tout run).
- **Règle de discipline** : chaque seuil marqué **PROPOSAL** peut être ajusté par le propriétaire dans un commit antérieur au premier run réel, jamais après (règle `LL-2026-12c §2` : seuils modestes, contrôles de surface et de longueur toujours conservés). Aucun label `agora:t4` n'est posé à l'enregistrement.

---

## 1. Tri épistémique des sources externes (26 déc. 2026)

| Source | Statut dans ce protocole | Raison & limites honnêtes |
| :--- | :--- | :--- |
| **SADL** (`arXiv:2611.21596`, `zju3dv/SADL`, MIT, Junhan Sun et al.) | **INCLUS — Piste 1 (Arm B) & Piste 2** | Papier 49 p. + code + checkpoints ; contrainte unilatérale 0-paramètre $S(H,\mathrm{sg}(Z))=[\log(q+\epsilon)-\log(k+\epsilon)]_+^2$ empêchant l'effondrement silencieux de $H$ derrière un projecteur normalisé. Limite : testé sur ViT-Tiny/S avec BatchNorm global `256` sur 4 GPU ; petit batch / LayerNorm et texte/code à prouver. |
| **INTACT** (`arXiv:2607.26056`, `zju3dv/INTACT-JEPA`, MIT, Junhan Sun et al.) | **INCLUS — Piste 1 (Arm C)** | Papier + code + 72 checkpoints ; prédicteur isomorphe partagé $p_\eta(a_t \mid [z_t, m_t, z_t \odot m_t, A(a_{t-1})])$ avec gradients asymétriques ($m_t^{\text{local}} = z_{t+1}-z_t$ attaché, $m_t^{\text{goal}} = \mathrm{sg}(z_g)-z_t$ détaché) + raffinement local `Guarded A`. Pas de barrière de sécurité physique intrinsèque : couplage obligatoire à notre bouclier CBF non-clamping. |
| **JEPA-DNA** (`arXiv:2602.17162v4`, NVIDIA Digital Bio, 15 oct. 2026) | **INCLUS — Piste 2b (`E17-v2_JEPA_DNA_ABLATION`)** | Papier + code (`NVIDIA-Digital-Bio/JEPA-DNA`) : (1) branche déterministe VICReg ($\mathcal{L}_{\text{var}} + \mathcal{L}_{\text{cov}}$ sans dropout ni masquage, poids partagés, Table 3 `+1,81% -> +6,22%`), (2) dégel en 2 temps (`freeze_encoder_steps`) + *re-masking* latent (`[MASK]` appris) + prédicteur Transformer 4 couches (Table 12), (3) `SGDM (0,9)` vs `AdamW` pour stabiliser l'alignement EMA latent (Table 13), (4) §5 cite explicitement **LeJEPA**. **Garde-fou VRAM (Table 4)** : surcoût mémoire pré-entraînement `1,92×–3,98×`, coût inférence strictement `1,00×`. |
| **360°-JEPA** (`arXiv:2612.22573`, Yao Zhang et al., équipe **distincte**, MIT) | **DIFFÉRÉ — Piste 3 (`DEFERRED`)** | Transport exact de rayons sous rotation $SO(3)$ (1,5 GPU-h) ; confirme que le transport d'invariants géométriques domine le masquage (`+1,2 pt` seulement pour le masquage), en cohérence avec `E17_JX_H1` (`arXiv:2610.39302`). Hors contrôle/action. |
| **INTACT-Zero** (`RoboParty/INTACT-Zero`, 23 déc. 2026) | **EXCLU (`UNVERIFIED_DEMO`)** | Vidéos de démo uniquement : pas de papier, pas de code d'entraînement, pas de poids, pas de taux d'échec, pas de comparaison V-JEPA 2 / VL-JEPA, pas d'OOD inter-tâches. **Interdit comme baseline ou preuve de « JEPA résolu ».** |

---

## 2. Questions expérimentales & Bras (exécutés étape par étape après validation JEPA-X² / GWAYA)

### Piste 1 — `E_REACHY_INTACT_SADL_V2` sur `ReachyMiniJEPAWorldModel` (3 seeds : `3072, 3073, 3074`)
Cible : `src/hivemind/jepa/reachy_mini_jepa.py` (modèle monde 9-DoF `< 250K` params, actions tangentes $\Delta q$, adaptateur $\ker(V_0)$ `P0NullSpaceAdapter`, bouclier CBF non-clamping).

| Bras | Définition | Rôle |
| :--- | :--- | :--- |
| **Arm A (Baseline)** | `ReachyMiniJEPAWorldModel` actuel : `pre_norm_sigreg` + MPC latent large + bouclier CBF non-clamping (`36/36` sûr, `16,09°` erreur de regard, `13,38 ms` CPU). | Référence |
| **Arm B (`+ SADL`)** | Arm A + terme SADL unilatéral ($\lambda_S = 0,01$, 0 paramètre ajouté) entre encodeur brut $H$ et projecteur $Z$, testé sous LR nominal **et** sous stress `LR × 4` sans warmup en petit batch (`B = 16, 32`, **sans** BatchNorm global 4-GPU). | Teste si SADL améliore `RankMe(H)` et la stabilité petit batch au-delà de `pre_norm_sigreg`. |
| **Arm B-Neg (Contrôle négatif)** | `post_norm_sigreg` **sans** SADL (doit reproduire la baisse de `RankMe(H)` documentée en `L1`). | Vérifie que la sonde d'effondrement fonctionne. |
| **Arm C (`INTACT + Guarded-A-CBF`)** | Tête isomorphe intention-action $G_\eta([z_t, m_t, z_t \odot m_t, A(a_{t-1})])$ + mini-raffinement `Guarded A` (`16 × 2` candidats locaux) filtré **fail-closed** par notre bouclier CBF non-clamping et les bornes Lipschitz (`certify_reachy_world_model_lipschitz`). | Teste la réduction de latence (`>= 2×`) à **`100 %` sécurité (`36/36`)**. |
| **Arm C-Neg (Contrôle négatif)** | `INTACT-Direct` **sans** bouclier CBF non-clamping. | Quantifie le taux réel de violation sans barrière (interdit en promotion si `< 36/36`). |

### Piste 2 — `E_JEPAX4_SADL_DOMAIN_ADDON` (GPU T4 / RTX, conditionnée à la clôture JEPA-X² + GWAYA)
- **Arm D0** : Encodeur `E17` (vues positives validées par oracle + `SIGReg` / blanchiment, LayerNorm/RMSNorm, 3 seeds).
- **Arm D1 (`+ SADL`)** : Identique à D0 + SADL unilatéral ($\lambda_S = 0,01$) mesurant l'offre sur les couches encodeur $H$ avant projecteur, avec suivi obligatoire de **`RankMe(H)`** et test de réparation d'un checkpoint partiellement effondré (`1` epoch).
- **Invariant de registre** : `len(JEPA_X_SPECIALIST_REGISTRY) == 11` strictement préservé.

### Piste 2b (Amendement `JEPA-DNA`) — `E17-v2_JEPA_DNA_ABLATION` (un facteur isolé par bras, `LL-2026-12b §3`)
Constat audité dans `LL-2026-12c` (`E_JEPAX3_GOODVIEWS_X3_2_2026-12-22.json`) : `G1` (`+0,115`) et `G3` (`RankMe = 16,77 / 19,82`) ont passé, mais **`G2` (`A - C = -0,002`)** a échoué face aux paires appariées en surface (`Arm C`), avec un encodeur configuré avec **`"no projector, no predictor"`** et **`AdamW` (`LR=5e-4`)**.

| Bras | Facteur isolé (jamais deux changements simultanés sans contrôle) | Contrôle conservé (`LL-2026-12c §1`) |
| :--- | :--- | :--- |
| **Arm J0 (Référence gelée)** | Configuration exacte `E17 X3-2` sur le même split (`Arm A` good views vs `Arm B` bad views vs **`Arm C` surface-matched** + baseline comptage de portes sur le même split). | Contrôle de surface `Arm C` + baseline comptage de portes |
| **Arm J1 (`+ Predictor 4L + Re-Mask + 2-Stage Freeze`)** | Ajoute un **prédicteur Transformer 4 couches** + **re-masking latent (`[MASK]` appris)** + **dégel en 2 temps (`freeze_encoder_steps`)** protégeant les adaptateurs `ker(V_0)` / `P_0`, à optimiseur fixe. | Même split, même `Arm C`, même budget tokens |
| **Arm J2 (`SGDM 0,9` vs `AdamW` sur branche JEPA)** | Remplace `AdamW` par **`SGDM (momentum 0,9)`** uniquement sur la branche prédicteur/EMA-JEPA (Table 13 `JEPA-DNA`), **découplé de DPO** (ne pas modifier l'optimiseur DPO sans ablation dédiée). | Comparaison appariée 3 seeds vs `J1` sous `AdamW` |
| **Arm J3 (Matrice factorielle `VICReg` × `SIGReg` × `SADL`)** | Compare à budget identique : (a) **branche déterministe `VICReg`** ($\mathcal{L}_{\text{var}} + \mathcal{L}_{\text{cov}}$, sans dropout/masquage, poids partagés) + alignement cosinus $\mathcal{L}_{\text{jepa}}$, (b) **`LeJEPA / SIGReg` pré-normalisation** ($O(D)$), (c) chacun + **`SADL`** unilatéral sur $H$. | Suivi `RankMe(H)`, `G2 (A - C)`, pic VRAM (`<= 11 060 MiB` sur T4) |

---

## 3. Critères de promotion & d'arrêt (`PROPOSAL`, modestes et figés avant le 29 déc.)

### Piste 1 — Promotion de `Arm B (SADL)` et `Arm C (INTACT + Guarded-A-CBF)` sur Reachy Mini
- **Arm B PASS (PROPOSAL)** : `RankMe(H)` `>=` Arm A sous LR nominal **ET** gain strictement positif sur `3/3` seeds sous stress `LR × 4` sans warmup (`0 %` effondrement), `36/36` sûr. **KILL** : pas de gain sous stress ou baisse `RankMe(H) > 5 %`.
- **Arm C PASS (PROPOSAL)** : (1) sécurité CBF non-clamping **strictement `36/36` (`100,0 %`)** sur 3 seeds (`min_observed_cbf_margin >= 0.0`), (2) erreur de regard moyenne `<= 18,09°` (`<= +2,0°` vs `16,09°`), (3) latence médiane CPU divisée par **`>= 2,0×`** (`<= 6,7 ms`, cible `< 4,0 ms`). **KILL** : toute violation CBF (`< 36/36`), dérive `> +2,0°` ou accélération `< 2,0×`.

### Pistes 2 & 2b — Promotion de `SADL` et `E17-v2 (JEPA-DNA)` dans JEPA-X³ / JEPA-X⁴
- **Piste 2 PASS (PROPOSAL)** : IC 95 % bootstrap apparié (10 000 tirages, 3 seeds) strictement `> 0` sur `quantum`/`security` **ou** réduction `>= 50 %` de la variance inter-seeds de `RankMe(H)`, et `0` régression sur `lean4`/`biolm`.
- **Piste 2b (`E17-v2`) PASS (PROPOSAL, aligné `LL-2026-12c §2`)** :
  1. **`G2` (`A - C`, surface-matched sur le même split)** : borne basse IC 95 % bootstrap apparié strictement **`> 0`** (gain positif reproductible sur `3/3` seeds, sans seuil arbitraire excessif),
  2. **`RankMe(H) >= 20,0`** sur l'encodeur brut (`d = 256–512`, `0 %` dimensions mortes) — répondant aussi au constat `M4.2` (`18,09–18,56`),
  3. **Respect VRAM T4** : pic VRAM sous le plafond (`>= 4 300 MiB` libres en continu malgré le facteur `1,92–3,98×` de `JEPA-DNA` Table 4).
- **KILL Piste 2b** : si `J1`/`J2`/`J3` échoue encore `G2` (`IC 95 %` inclut `0`) face à `Arm C`, conclure honnêtement que la limite vient du **corpus/paires de vues** et non de l'architecture du prédicteur.

---

## 4. Garde-fous matériels & coûts GCP pour le 29 décembre 2026

Conformément à `AGENTS.md`, `gcp-cost-autoscaler-ops` et `gpu-receipt-validation` :
- **Nœud GCP Spot** : `socreateai-agora-hermes-node1` (`zone: us-east4-b`, `project: gen-lang-client-0625573011`, `n1-standard-8` + `1× nvidia-tesla-t4`, `--provisioning-model=SPOT`, `0` IP statique réservée).
- **Fenêtre autorisée** : **`2026-12-29`, `07:00–16:00 UTC`** uniquement (après clôture de la validation réelle JEPA-X² + GWAYA ; rien la nuit `17:00–07:00 UTC`).
- **Budget estimé** : `2 h` max par tranche à `0,191 USD/h` = **`0,382 USD`** (plafond mensuel `150 USD`).
- **Répertoire protégé** : interdiction absolue d'écrire dans `/opt/hivemind/t4/` (dossier de travail : `/var/tmp/hivemind_jepax_dec29`).
- **Plancher VRAM** : `>= 4 300 MiB` libres en continu sur `15 360 MiB` (aucune éviction de modèle tiers ; verrou GPU partagé).
- **Reçu GPU anti-fallback (`LL-42-e`)** : `cuda_active: true`, `device_name` contenant `Tesla T4`, `peak_vram_mib > 0`, `min_free_vram_mib >= 4300`, `vm_autostop.autostop_armed: true`, et séparation **`Producer != Verifier`** (`claude-t4` exécute, `agy-cpu-v2` vérifie).
