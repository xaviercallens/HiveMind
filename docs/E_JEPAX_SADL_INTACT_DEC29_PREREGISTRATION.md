# E-JEPAX-SADL-INTACT-DEC29 : Pré-enregistrement SADL + INTACT (`Guarded-A-CBF`) pour l'évolution de JEPA-X (2026-12-26)

- **Statut** : **Enregistré, non exécuté (`registered_not_run`)** — `0 MiB` GPU utilisé à la date d'enregistrement (`2026-12-26`).
- **Fenêtre GPU planifiée** : **mardi 29 décembre 2026 (`2026-12-29`, `07:00–16:00 UTC`)**, uniquement après le « go » explicite du propriétaire (GCP Spot Tesla T4 `socreateai-agora-hermes-node1` en `us-east4-b`, ou RTX 2080/2070 locale).
- **Contrat machine scellé** : `artifacts/experiments/PREREG_E_JEPAX_SADL_INTACT_2026-12-29.json` (`config_sha256` figé avant tout run).
- **Règle de discipline** : chaque seuil marqué **PROPOSAL** peut être ajusté par le propriétaire dans un commit antérieur au premier run réel, jamais après. Aucun label `agora:t4` n'est posé à l'enregistrement.

---

## 1. Tri épistémique des sources externes (26 déc. 2026)

| Source | Statut dans ce protocole | Raison |
| :--- | :--- | :--- |
| **SADL** (`arXiv:2611.21596`, `zju3dv/SADL`, MIT, Junhan Sun et al.) | **INCLUS — Piste 1 (Arm B) & Piste 2** | Papier 49 p. + code + checkpoints publics ; contrainte unilatérale 0-paramètre $S(H,\mathrm{sg}(Z))=[\log(q+\epsilon)-\log(k+\epsilon)]_+^2$ empêchant l'effondrement silencieux de l'encodeur $H$ derrière un projecteur normalisé. Limite connue : testé sur ViT-Tiny/S avec BatchNorm global `256` sur 4 GPU ; le régime petit batch / LayerNorm et le texte/code restent à prouver. |
| **INTACT** (`arXiv:2607.26056`, `zju3dv/INTACT-JEPA`, MIT, Junhan Sun et al.) | **INCLUS — Piste 1 (Arm C)** | Papier + code + 72 checkpoints ; prédicteur isomorphe partagé $p_\eta(a_t \mid [z_t, m_t, z_t \odot m_t, A(a_{t-1})])$ avec gradients asymétriques ($m_t^{\text{local}} = z_{t+1}-z_t$ attaché, $m_t^{\text{goal}} = \mathrm{sg}(z_g)-z_t$ détaché) + raffinement local `Guarded A`. Pas de barrière de sécurité physique intrinsèque : doit être couplé à notre bouclier CBF non-clamping. |
| **360°-JEPA** (`arXiv:2612.22573`, Yao Zhang et al., équipe **distincte**, MIT) | **DIFFÉRÉ — Piste 3 (`DEFERRED`)** | Transport exact de rayons sous rotation $SO(3)$ (1,5 GPU-h) ; confirme que les vues d'invariants géométriques dominent le masquage (`+1,2 pt` seulement pour le masquage), en cohérence avec `E17_JX_H1` (`arXiv:2610.39302`). Hors périmètre contrôle/action. |
| **INTACT-Zero** (`RoboParty/INTACT-Zero`, 23 déc. 2026) | **EXCLU (`UNVERIFIED_DEMO`)** | Vidéos de démo uniquement : pas de papier, pas de code d'entraînement, pas de poids, pas de taux d'échec, pas de comparaison V-JEPA 2 / VL-JEPA, pas d'OOD inter-tâches. **Interdit comme baseline ou preuve de « JEPA résolu ».** |

---

## 2. Questions expérimentales & Bras (exécutés vers le 29 déc. 2026)

### Piste 1 — `E_REACHY_INTACT_SADL_V2` sur `ReachyMiniJEPAWorldModel` (3 seeds : `3072, 3073, 3074`)
Cible : `src/hivemind/jepa/reachy_mini_jepa.py` (modèle monde 9-DoF `< 250K` params, actions tangentes $\Delta q$, adaptateur $\ker(V_0)$ `P0NullSpaceAdapter`, bouclier CBF non-clamping).

| Bras | Définition | Rôle |
| :--- | :--- | :--- |
| **Arm A (Baseline)** | `ReachyMiniJEPAWorldModel` actuel : `pre_norm_sigreg` + MPC latent large + bouclier CBF non-clamping (`36/36` sûr, `16,09°` erreur de regard, `13,38 ms` CPU). | Référence |
| **Arm B (`+ SADL`)** | Arm A + terme SADL unilatéral ($\lambda_S = 0,01$, 0 paramètre ajouté) entre encodeur brut $H$ et projecteur $Z$, testé sous LR nominal **et** sous stress `LR × 4` sans warmup en petit batch (`B = 16, 32`, **sans** BatchNorm global 4-GPU). | Teste si SADL améliore `RankMe(H)` et la stabilité petit batch au-delà de `pre_norm_sigreg`. |
| **Arm B-Neg (Contrôle négatif)** | `post_norm_sigreg` **sans** SADL (doit reproduire la baisse de `RankMe(H)` documentée en `L1`). | Vérifie que la sonde d'effondrement fonctionne. |
| **Arm C (`INTACT + Guarded-A-CBF`)** | Tête isomorphe intention-action $G_\eta([z_t, m_t, z_t \odot m_t, A(a_{t-1})])$ + mini-raffinement `Guarded A` (`16 × 2` candidats locaux) filtré **fail-closed** par notre bouclier CBF non-clamping et les bornes Lipschitz (`certify_reachy_world_model_lipschitz`). | Teste la réduction de latence (`>= 2×`) à **`100 %` sécurité (`36/36`)**. |
| **Arm C-Neg (Contrôle négatif)** | `INTACT-Direct` **sans** bouclier CBF non-clamping. | Quantifie le taux réel de violation sans barrière (interdit en promotion si `< 36/36`). |

### Piste 2 — `E_JEPAX4_SADL_DOMAIN_ADDON` (GPU T4 / RTX, conditionnée à `E17_JX_H1`)
Condition d'entrée : `E17_JX_H1` (`docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md`) exécuté sur `quantum` et/ou `security`.
- **Arm D0** : Encodeur `E17_JX_H1` (vues positives validées par oracle + `SIGReg` / blanchiment, LayerNorm/RMSNorm, 3 seeds).
- **Arm D1 (`+ SADL`)** : Identique à D0 + SADL unilatéral ($\lambda_S = 0,01$) mesurant l'offre sur les couches encodeur $H$ avant projecteur, avec suivi obligatoire de **`RankMe(H)`** (pas uniquement `RankMe(Z)`) et **réparation d'un checkpoint partiellement effondré** (`1` epoch).
- **Invariant de registre** : `len(JEPA_X_SPECIALIST_REGISTRY) == 11` strictement préservé.

---

## 3. Critères de promotion & d'arrêt (`PROPOSAL`, figés avant le 29 déc.)

### Piste 1 — Promotion de `Arm B (SADL)` sur Reachy Mini
- **PASS (PROPOSAL)** : `RankMe(H)` de Arm B `>=` Arm A sous LR nominal **ET** gain strictement positif sur `3/3` seeds sous stress `LR × 4` sans warmup (`0 %` d'effondrement), sans dégradation de sécurité (`36/36`).
- **KILL** : aucun gain sous stress `LR × 4` ou baisse de `RankMe(H)` `> 5 %` -> conserver `pre_norm_sigreg` seul sur les petits MLP Reachy.

### Piste 1 — Promotion de `Arm C (INTACT + Guarded-A-CBF)` sur Reachy Mini
- **PASS (PROPOSAL)** :
  1. Sécurité CBF non-clamping **strictement `36/36` (`100,0 %`)** sur les `3` seeds (`min_observed_cbf_margin >= 0.0`),
  2. Erreur de regard moyenne `<= 18,09°` (tolérance max `+2,0°` vs `16,09°` baseline, idéalement `<= 16,09°`),
  3. Latence médiane CPU divisée par **`>= 2,0×`** (`<= 6,7 ms` vs `13,38 ms`, cible `< 4,0 ms`).
- **KILL** : toute violation CBF (`< 36/36`), toute dérive d'erreur de regard `> +2,0°`, ou accélération `< 2,0×` -> ne pas remplacer le MPC actuel.

### Piste 2 — Promotion de `Arm D1 (SADL)` dans JEPA-X⁴ (`E17_JX_H1`)
- **PASS (PROPOSAL)** : IC 95 % bootstrap apparié (10 000 tirages, 3 seeds) strictement `> 0` sur l'alignement inter-domaines (`quantum`/`security`) **ou** réduction `>= 50 %` de la variance inter-seeds de `RankMe(H)`, **et** `0` régression hors tolérance sur `lean4` et `biolm`.
- **KILL** : IC 95 % incluant `0` et aucune stabilisation de `RankMe(H)`, ou toute régression sur `lean4`/`biolm` -> abandonner SADL sur encodeurs LLM LayerNorm.

---

## 4. Garde-fous matériels & coûts GCP pour le 29 décembre 2026

Conformément à `AGENTS.md`, `gcp-cost-autoscaler-ops` et `gpu-receipt-validation` :
- **Nœud GCP Spot** : `socreateai-agora-hermes-node1` (`zone: us-east4-b`, `project: gen-lang-client-0625573011`, `n1-standard-8` + `1× nvidia-tesla-t4`, `--provisioning-model=SPOT`, `0` IP statique réservée).
- **Fenêtre autorisée** : **`2026-12-29`, `07:00–16:00 UTC`** uniquement (rien la nuit `17:00–07:00 UTC`).
- **Budget estimé** : `2 h` max à `0,191 USD/h` = **`0,382 USD`** (plafond mensuel `150 USD`).
- **Répertoire protégé** : interdiction absolue d'écrire ou lire en écriture dans `/opt/hivemind/t4/` (dossier de travail imposé : `/var/tmp/hivemind_jepax_dec29`).
- **Plancher VRAM** : `>= 4 300 MiB` libres en continu sur `15 360 MiB` (aucune éviction de modèle tiers ; prise/libération du verrou GPU partagé).
- **Reçu GPU anti-fallback (`LL-42-e`)** : exiger `cuda_active: true`, `device_name` contenant `Tesla T4`, `peak_vram_mib > 0`, `min_free_vram_mib >= 4300`, `vm_autostop.autostop_armed: true`, et séparation **`Producer != Verifier`** (`claude-t4` exécute, `agy-cpu-v2` vérifie les empreintes SHA-256 et les critères d'arrêt).
