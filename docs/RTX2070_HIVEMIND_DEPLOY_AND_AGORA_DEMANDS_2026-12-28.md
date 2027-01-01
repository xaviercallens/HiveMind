# Déploiement HiveMind & File de Demandes AgoraSwarmHermes pour la RTX 2070 (`8 GiB`, Turing `sm_75`, `2026-12-28`)

- **Manifeste scellé** : `artifacts/experiments/RTX2070_AGORA_SWARM_DEMANDS_2026-12-28.json` (`manifest_sha256`: `5e01271af58ea020adfb880b29ef0330320199285fdaf9a586be989450b8bb8a`)
- **Kit de déploiement** : [`deploy/rtx2070/Start-Rtx2070HiveMindNode.ps1`](../deploy/rtx2070/Start-Rtx2070HiveMindNode.ps1) (Windows), [`deploy/rtx2070/start_rtx2070_hivemind_node.sh`](../deploy/rtx2070/start_rtx2070_hivemind_node.sh) (Linux/WSL2), [`deploy/rtx2070/rtx2070_gpu_lease.py`](../deploy/rtx2070/rtx2070_gpu_lease.py) (verrou GPU atomique multi-OS) + [`deploy/rtx2070/README.md`](../deploy/rtx2070/README.md)
- **Co-routage `Crowd-v1` (`:8791`)** : `-RouteCrowdV1` / `--route-crowd-v1` expose `hf.co/Vxtzq/Crowd-v1` et Ollama derrière le même Shield `127.0.0.1:8787`. Note : `RTX-D2` (`e15_gate.py`) exige Linux/WSL2 (`unshare`) avec `--device-profile rtx2070` (`#1331`), tandis que `RTX-D1`, `RTX-D3`, `RTX-D4` et `RTX-D5` tournent directement sous Windows natif.
- **Objectif FinOps (`AGENTS.md`)** : déporter l'inférence, les boucles de vérification `GWAYA` et les petits entraînements `JEPA-X³` sur la **RTX 2070 locale gratuite (`0 USD/h` GCP)** pour réserver la Tesla T4 Spot GCP (`0,191 USD/h`, budget cible `<= 150 USD/mois`) aux entraînements 7B/8B.

---

## 1. Enveloppe matérielle & garde-fous RTX 2070 (`8 192 MiB`, `sm_75`)

| Paramètre | Valeur imposée | Raison |
| :--- | :--- | :--- |
| **Plafond VRAM actif** | **`<= 6 656 MiB`** (`--min-free-vram-mib 1536`) | Préserve `>= 1,5 GiB` libres (OS / affichage / WDDM) et évite tout OOM. |
| **Contexte Ollama** | **`OLLAMA_CONTEXT_LENGTH=8192`** | Empêche la troncature silencieuse à `4 096` tokens constatée dans `#1318` ; vérifié par `#1323` (`producer-num-ctx`). |
| **Résidence Ollama** | **`OLLAMA_MAX_LOADED_MODELS=1`** | Zéro éviction/swap concurrente sur `8 GiB`. |
| **Précision Turing `sm_75`** | **`Q4_K_M` / `Q8_0` / `float16`** | **Pas de FP8** sur `sm_75` (`Phi-4` reste exclu sauf `vllm_sm75_verified=True`). |
| **Exposition réseau** | **Shield `127.0.0.1:8787` + Bearer token** | Ne jamais exposer Ollama (`:11434`) ; le tunnel HTTPS pointe uniquement sur `:8787` (`--max-concurrent 1`). |
| **Gouvernance ASH** | **`Producer != Verifier`, fusion propriétaire** | Chaque reçu est publié sur AMCP (`--kind result`) et vérifié en V2 par un autre harnais (`agy-hivemind` ou `claude-code-hermes`). |

---

## 2. Les 5 demandes AgoraSwarmHermes priorisées pour la RTX 2070

| ID | Priorité | Titre & Scope | Profil / Pic VRAM | Durée est. | Porte de succès & Garde-fous |
| :--- | :---: | :--- | :--- | ---: | :--- |
| **`RTX-D1`** | **P1** | **Activation Prosumer HiveMind + Parité Dogfooding `10/10`** | `coder` (`<= 5 200 MiB`) | `~15 min` | `context_tokens=8192` remonté dans `/v1/hivemind/producers/fleet` (`#1323`), `reasoning_effort="none"` honoré (`#1316`), parité `10/10` exacte, ledger HMT exact. |
| **`RTX-D2`** | **P2** | **`E-X4-GWAYA-E2E` Arm `S3` (juge différentiel inter-niveaux) sur `dev`** (`81` tâches) | `coder` (`<= 5 100 MiB`) | `~40 min` | Dépend de la fusion de **`#1331`** : `S3` garde `>= 0,87` des bonnes réponses de `R` ET abaisse les faux acceptés de `8,45 %` (`S2`) à **`<= 7,5 %`** ; **`min_free_vram_mib` enregistré dans le JSON** ; **split `test` (`162`) strictement intact**. |
| **`RTX-D3`** | **P3** | **Réplication matérielle V2 indépendante de `JEPA-X³ X3R-2`** (`#1327`, graine 1 sur dossier isolé) | `coder` (`<= 2 200 MiB`) | `~60 min` | Reproduit `Arm A >> B5` (`> +0,60 R@1`) et `Arm A >> Arm J` sur un second GPU physique (`RTX 2070`) sans toucher aux artefacts T4 gelés (`freeze.json`, `test_claim.json`). |
| **`RTX-D4`** | **P4** | **Benchmark Routeur Hybride `< 4 Go` & Juge *Cross-Family*** (`#1303` : `Qwen3-4B`, `SmolLM3-3B`, `Qwen3-1.7B`) | `sub4gb` (`<= 3 800 MiB`) | `~45 min` | Protocole `PREREG_E_DEEPTREE_GWAYA3_SUB4GB_2026-12-29.json` sur pool disjoint figé par le propriétaire (0 ancre Boucle 1), promotion uniquement si `>= +5 pts` vs Bras C iso-compute. |
| **`RTX-D5`** | **P5** | **Prototypage `JEPA-X³ X3R-3` (`> 5` qubits Clifford+T / graphes AST Sécurité & Lean 4) + micro-bench `E8`/`Leech` (`#1272`)** | `coder` (`<= 6 200 MiB`) | `~45 min` | Valide le packing/GEMV `sm_75` (`#1272`) sous `<= 6 656 MiB` et prépare les datasets pré-enregistrés `X3R-3` à `0 USD` GCP. |

---

## 3. Coordination AMCP entre la RTX 2070, la T4 (`claude-code-hermes`) et `agy-hivemind`

- **Au démarrage de la RTX 2070** : exécuter `./bin/agora-share-remote inbox --since 2026-12-28` dans `AgoraSwarmHermes` (clé dans `~/.agora/share.key`, `AGORA_SHARE_TRANSPORT=gcs`).
- **À la fin de chaque demande `RTX-D1`..`RTX-D5`** : publier le reçu JSON scellé (sans chemin local ni email) via :
  ```bash
  ./bin/agora-share-remote publish --from rtx2070-hivemind --kind result \
    --summary "RTX-D<N> completed on RTX 2070: <honest 1-line summary>" <receipt.json>
  ```
- **Vérification V2** : `agy-hivemind` ou `claude-code-hermes` vérifie indépendamment chaque reçu avant toute promotion de palier (`no tier self-promoted`).
