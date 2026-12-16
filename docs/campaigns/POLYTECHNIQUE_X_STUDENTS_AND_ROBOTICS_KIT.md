<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# École Polytechnique (`l'X`) Students & Open Robotics Campaign Kit (`CHALLENGE-X1..X4` × `Reachy Mini` × `LeRobot`)

> **Audience:** École Polytechnique (`l'X`) students (`PSC`, `3A`, `X-IA`, `X-Robotique`, `X-Maths`, `Binet Réseau`), `AX` Alumni, Pollen Robotics **Reachy Mini** builders, and **Hugging Face `LeRobot` (`SO-100`/`SO-101`)** open-robotics makers.  
> **Live Challenge Hub:** `/challenge-x` · **Calendar Clinic:** Saturday Dec 19, 2026 (`14:00–16:00 UTC` / `/calendar/jepa-x-xmas-2026.ics`) · **Reachy Mini Technical Manual:** [`docs/REACHY_MINI_JEPA_INTEGRATION.md`](../REACHY_MINI_JEPA_INTEGRATION.md) · **Charter:** `0.00 EUR / 0.00 USD` (`AGPL-3.0`, personal/student machines only).

---

## 1. L'Esprit de l'X : Quatre Défis Ouverts Mathématiques, Physique & Robotique (`CHALLENGE-X1`–`CHALLENGE-X4`)

Face aux modèles fermés consommateurs de gigawatts, cette campagne fédère quatre briques françaises et open-source complémentaires : **Yann LeCun (`JEPA` / `SIGReg`)**, **Pollen Robotics × Hugging Face (`Reachy Mini` / `LeRobot`)**, **Mistral AI (`Mistral Crash Dynamics 1.5B`, poids ouverts en janv. 2027)** et **HiveMind (`JEPA-X` dans $\ker(V_0)$)**.

| Défi | Public `l'X` & Robotique | Modèle HiveMind Intégré | Livrable Étudiant / Maker (`PSC`, `3A`, Open-Source) |
| :--- | :--- | :--- | :--- |
| **`CHALLENGE-X1`** *(Monge–Grassmann en Lean 4)* | `X-Maths`, `X-IA`, `PSC` Maths/Info | `hivemind/jepa-leanlm` | Étendre [`lean4/JepaLeanMMLeCunSpec.lean`](../../lean4/JepaLeanMMLeCunSpec.lean) (`T1–T30`, `0 sorry`) : borner l'enveloppe SVD `TSV-M` + Sparse Top-$k$ pour $N \in \{6, 12, 18, 24, 32\}$ briques `ker(V_0)` et entraîner LeanLM sur **Trap v3**. |
| **`CHALLENGE-X2`** *(Stewart–Gough `Reachy Mini` & `LeRobot`)* | `X-Robotique`, makers `Reachy Mini` / `SO-101` | `hivemind/jepa-reachy-mini-v1` | Passer de la simulation `DOP853` (`36/36` sûr, `0.9596` AUROC *simulation uniquement*) au simulateur **MuJoCo (`reachy-mini-daemon --sim`)** puis au robot physique via `PROTO-R1..R3` (`LeRobotDataset`, `0` vidéo domestique envoyée). |
| **`CHALLENGE-X3`** *(Clausius–Duhem & `Mistral Crash Dynamics`)* | `X-Mécanique`, Calcul Scientifique (`rusty-SUNDIALS`) | `hivemind/jepa-crashlm-v1` | Connecter [`src/hivemind/jepa/crash_elastoplastic_oracle.py`](../../src/hivemind/jepa/crash_elastoplastic_oracle.py) (`8/8` tâches vérifiées) au modèle ouvert `1.5B` *Mistral Crash Dynamics* en janvier 2027 et auditer la dissipation plastique sans clamping. |
| **`CHALLENGE-X4`** *(Fédération Citoyenne `8 Go`)* | Étudiants / Alumni `AX` / Gamers PC | `hivemind/jepa-controllm-v2` | Reproduire le factoriel `4 bras × 3 seeds` (`SIGReg` pré-norm vs `InfoNCE` vs sans-JEPA) sur GPU `8 Go` grand public avec adaptateurs `~40 Mo` dans $\ker(V_0)$ et `RankMe > 20` en FP16. |

---

## 2. Kit de Démarrage Rapide (`< 5 minutes`, CPU ou GPU `8 Go`)

### A. Piste Robotique `Reachy Mini` + `LeRobot` (`CHALLENGE-X2` & `PROTO-R1..R3`)
```bash
# 1. Installer le simulateur officiel MuJoCo Reachy Mini + Hugging Face LeRobot
uv pip install "reachy-mini[mujoco]" lerobot

# 2. Démarrer le démon local MuJoCo (loopback 127.0.0.1:8000 uniquement, 0 cloud)
reachy-mini-daemon --sim

# 3. Vérifier le contrôleur non-clamping 9-DoF Stewart-Gough + export LeRobotDataset
CUDA_VISIBLE_DEVICES="" uv run pytest tests/test_reachy_mini_jepa_v1.py
```

#### Trois Protocoles Robotiques Reproductibles (`PROTO-R1` – `PROTO-R3`)
1. **`PROTO-R1` (ArUco *Push-T* SE(2) imprimable A3/A4) :** vérifier la conservation de pose SE(2) sim-to-real sans clamping silencieux.
2. **`PROTO-R2` (`SO-101` Arche d'Obstacle sous Bouclier CBF) :** exécuter `JEPA-ControlLM` (`hivemind/jepa-controllm-v2`) en journalisant chaque veto CBF réel comme *Hard Negative* vérifié.
3. **`PROTO-R3` (`Reachy Mini` Perception Active & Friction Sim-to-Real) :** entraîner localement un adaptateur `P0NullSpaceAdapter` (`||delta_W @ V0.T|| < 1e-5`) sur la friction réelle de vos servomoteurs sans jamais téléverser aucune vidéo domestique.

### B. Piste Formalisation Lean 4 (`CHALLENGE-X1`) & Mécanique de Crash (`CHALLENGE-X3`)
```bash
# Vérifier les 30 théorèmes Lean 4 (0 sorry)
cd lean4 && lake env lean JepaLeanMMLeCunSpec.lean && cd ..

# Vérifier l'oracle élastoplastique 3D de Clausius-Duhem (8/8) + boucle quotidienne
CUDA_VISIBLE_DEVICES="" uv run python scripts/run_challenge_x_daily_loop.py

# Vérifier le banc M4.1/M4.2 P_0 + pre-norm SIGReg (RankMe > 20)
CUDA_VISIBLE_DEVICES="" uv run python scripts/validate_challenge_x_t4_and_rtx2070_small_case.py --role cpu-dry-run
```

---

## 3. Messages Prêts à Diffuser (Binets `l'X`, Groupes `AX`, Discord `LeRobot` & Pollen Robotics)

### A. Message Étudiants École Polytechnique (`PSC` / `3A` / `X-IA` / `X-Robotique` / `AX`) — Français

**Objet :** *Défis Open-Source Vacances de Noël (`l'X` × `JEPA-X` × `Reachy Mini` / `LeRobot`) — Maths Formelles Lean 4, Robotique 9-DoF & Physique du Crash (`0 EUR`, `AGPL-3.0`)*

> Bonjour à toutes et tous (`PSC`, `3A`, `X-IA`, `X-Robotique`, alumni `AX`),
>
> Pendant les vacances de Noël (**15 déc. 2026 – 5 janv. 2027**, avec une clinique d'embarquement le **samedi 19 décembre à 15h00 heure de Paris**), nous ouvrons quatre défis scientifiques open-source (**`CHALLENGE-X1` à `CHALLENGE-X4`**) dans le cadre du projet citoyen **HiveMind / JEPA-X** (`0,00 EUR`, licence `AGPL-3.0`, 100 % machines personnelles / étudiantes) :
>
> 1. **`CHALLENGE-X1` (Lean 4 — Monge & Grassmann) :** nous avons déjà formalisé 30 théorèmes sans `sorry` (dont les bornes de Welch–Grassmann `T29–T30` pour la composition d'adaptateurs dans $\ker(V_0)$). Prochaine étape : prouver l'enveloppe spectrale `TSV-M` + Sparse Top-$k$ pour $N > 24$ et battre notre nouveau benchmark honnête **Trap v3** (`0,61` AUROC).
> 2. **`CHALLENGE-X2` (Robotique `Reachy Mini` × `LeRobot`) :** notre modèle du monde CPU `JEPA-ReachyMini-v1` (pré-norm `SIGReg` + bouclier CBF Stewart–Gough 9-DoF) atteint `36/36` trajectoires sûres en simulation `DOP853` sans clamping silencieux. Nous cherchons des équipes étudiantes pour le valider sous **MuJoCo (`reachy-mini-daemon --sim`)** et sur bras `SO-101` / `Reachy Mini` physiques (`PROTO-R1..R3`).
> 3. **`CHALLENGE-X3` (Physique du Crash × `Mistral Crash Dynamics`) :** oracle élastoplastique de Clausius–Duhem déjà vérifié (`8/8`), prêt à être branché sur les poids ouverts `1.5B` de Mistral en janvier 2027.
> 4. **`CHALLENGE-X4` (IA Frugale `8 Go`) :** entraîner des briques spécialistes `~40 Mo` sur laptop/PC personnel sans datacenter géant.
>
> Chaque contribution vérifiée est créditée nommément dans les dépôts GitHub, Zenodo (`10.5281/zenodo.24868986`) et l'article scientifique en préparation.
> - Hub des défis : `https://hivemind-openrouter-1003063861791.us-central1.run.app/challenge-x`
> - Calendrier `.ics` : `https://hivemind-openrouter-1003063861791.us-central1.run.app/calendar/jepa-x-xmas-2026.ics`
> - Dépôt & guide Reachy Mini : `https://github.com/xaviercallens/HiveMind` (`docs/REACHY_MINI_JEPA_INTEGRATION.md`)

### B. Message Communauté Robotique (`Hugging Face LeRobot` Discord & `Pollen Robotics Reachy Mini`) — English

> **Open Robotics Holiday Challenge (`CHALLENGE-X2` / `PROTO-R1..R3`): Non-Clamping 9-DoF Stewart–Gough CBF World Model for Reachy Mini & `SO-101` (`LeRobotDataset`)**
>
> Hey LeRobot & Reachy Mini builders!
>
> Naive policies tracking wide-azimuth targets (`±75°` to `±145°`) on Reachy Mini trigger silent neck-differential clamping (`|head_yaw - body_yaw| <= 65°`). We just integrated **`hivemind/jepa-reachy-mini-v1`** and **`hivemind/jepa-controllm-v2`** into HiveMind (`AGPL-3.0`, `0.00 EUR`) with:
> - Pre-normalization `SIGReg` latent world model (`RankMe = 24.43/64`, `0%` dead dims) + analytical Stewart–Gough CBF veto (`36/36` safe in our `DOP853` simulation — explicitly labeled *simulation-only* until we validate on live MuJoCo & hardware!).
> - Native `LeRobotDataset` frame export (`to_lerobot_episode_frames`) and `ReachyMiniBridge` supporting `"dop853_twin"`, `"sdk"`, and loopback `"daemon_http"` (`127.0.0.1:8000`).
> - **Zero home video uploads:** sim-to-real servo-friction calibration shares only tiny `ker(V_0)` `P_0` adapter deltas (`||delta_W @ V0.T|| < 1e-5`).
>
> Join our Dec 19 MuJoCo & `SO-101` onboarding clinic (`/challenge-x` · `/calendar/jepa-x-xmas-2026.ics`) or test right now:
> `uv pip install "reachy-mini[mujoco]" lerobot && reachy-mini-daemon --sim`
