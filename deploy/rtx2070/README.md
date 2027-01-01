# Déploiement HiveMind + AgoraSwarmHermes sur RTX 2070 (`8 GiB`, Turing `sm_75`, `0 USD/h` GCP)

Ce répertoire regroupe le kit complet (Windows PowerShell + Linux/WSL2 Bash + verrou GPU multi-OS) pour connecter une **NVIDIA RTX 2070 (`8 192 MiB`)** à **HiveMind OpenRouter** (producteur / prosumer) et à **AgoraSwarmHermes (`ASH v1.0.0` via AMCP sur GCS)**, afin de décharger la Tesla T4 Spot GCP (`budget <= 150 USD/mois`).

## 1. Contraintes matérielles RTX 2070 (`sm_75`) & leçons intégrées (`#1316`, `#1318`, `#1323`)
- **Enveloppe VRAM sûre** : **`<= 6 656 MiB`** utilisés (`--min-free-vram-mib 1536` préserve `>= 1,5 GiB` pour l'OS / affichage / WDDM).
- **Contexte obligatoire `8 192` tokens** : démarrer Ollama avec **`OLLAMA_CONTEXT_LENGTH=8192`** et **`OLLAMA_MAX_LOADED_MODELS=1`**. Sans cela, l'endpoint OpenAI d'Ollama tronque silencieusement à `4 096` tokens (`#1318`) ; grâce à `#1323`, l'agent remonte `context_length` depuis `/api/ps` et le gateway refuse toute requête qui déborde.
- **Turing `sm_75`** : **pas de FP8 ni BF16** (`GGUF Q4_K_M`/`Q8_0` ou `float16 + GradScaler` uniquement).
- **Co-routage `Crowd-v1` (`:8791`)** : si `hf.co/Vxtzq/Crowd-v1` tourne déjà sur `http://127.0.0.1:8791`, passez `-RouteCrowdV1` (PowerShell) ou `--route-crowd-v1` (Bash) pour exposer **à la fois** Ollama et `Crowd-v1` derrière un unique **Producer Shield** sur `127.0.0.1:8787` (`--pinned-vram-mib 1200` par défaut).
- **Sécurité** : ne jamais exposer Ollama (`:11434`) ni `Crowd-v1` (`:8791`) sur Internet ; pointer le tunnel HTTPS uniquement vers `127.0.0.1:8787`.

## 2. Démarrage Windows (PowerShell natif)

```powershell
# Variables d'environnement (ne jamais passer les clés sur la ligne de commande)
$env:HIVEMIND_API_KEY = "hm-VOTRE_CLE_PRODUCTEUR"
$env:HIVEMIND_ENDPOINT_TOKEN = (python -c "import secrets; print(secrets.token_urlsafe(32))")
$env:HIVEMIND_PUBLIC_ENDPOINT = "https://votre-tunnel-rtx2070.example.com"  # -> http://127.0.0.1:8787

# 1) Vérification à blanc (0 GPU, 0 réseau) avec co-routage Crowd-v1 (:8791)
pwsh -File deploy/rtx2070/Start-Rtx2070HiveMindNode.ps1 -Profile coder -RouteCrowdV1 -DryRun

# 2) Démarrage réel (Shield :8787 + Agent vers HiveMind OpenRouter)
pwsh -File deploy/rtx2070/Start-Rtx2070HiveMindNode.ps1 -Profile coder -RouteCrowdV1
```

## 3. Démarrage Linux / WSL2 (Bash)

```bash
export HIVEMIND_API_KEY="hm-VOTRE_CLE_PRODUCTEUR"
export HIVEMIND_ENDPOINT_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export HIVEMIND_PUBLIC_ENDPOINT="https://votre-tunnel-rtx2070.example.com"

bash deploy/rtx2070/start_rtx2070_hivemind_node.sh --profile coder --route-crowd-v1 --dry-run
bash deploy/rtx2070/start_rtx2070_hivemind_node.sh --profile coder --route-crowd-v1
```

## 4. Verrou GPU multi-OS (`rtx2070_gpu_lease.py`) & compatibilité des demandes
- [`deploy/rtx2070/rtx2070_gpu_lease.py`](rtx2070_gpu_lease.py) fournit un verrou JSON atomique compatible Windows et Linux (`RTX2070_LEASE_FILE` en variable d'environnement, défaut `~/.agora/rtx2070.lock`) implémentant l'API Python de `scripts/jepax3_x3r2.py` (`--lease`) **et** la CLI de `scripts/x4_gwaya_e2e_eval.py` / `scripts/hivemind_dogfood_parity.py`.
- **Note `RTX-D2` (`E-X4-GWAYA-E2E` Arm `S3`)** : la sandbox fail-closed [`scripts/e15_gate.py`](../../scripts/e15_gate.py) repose sur `unshare` Linux ; sur une station Windows, exécutez `RTX-D2` depuis **WSL2** en pointant `--ollama-url http://127.0.0.1:11434 --device-profile rtx2070 --lease-tool deploy/rtx2070/rtx2070_gpu_lease.py` (après fusion de PR `#1331`). Les demandes `RTX-D1`, `RTX-D3` (`torch` FP16), `RTX-D4` et `RTX-D5` tournent directement sous Windows natif.

## 5. Profils disponibles

| Profil | Modèles servis (`catalog.py`) | Pic VRAM estimé | Usage prioritaire |
| :--- | :--- | ---: | :--- |
| **`moe-inference`** *(pur inférence MoE)* | `granite-moe=granite3.1-moe:3b` (MoE sparse `3B`/`800M` actifs), `coder=qwen2.5-coder:7b` (alias MoE `moe-rust-kernel`, `moe-python-perf`), `coder-lite=qwen2.5-coder:3b` (+ `crowd-v1` via `-RouteCrowdV1`) | `~2,0–5,1 GiB` | **Producteur pur inférence MoE** à `0 USD/h` GCP ; bloque `gpt-oss:20b` (`14 Go`) et `qwen3-coder:30b` (`19 Go`) en `403` (*fail-closed* hors enveloppe `8 Go`) |
| **`coder`** | `coder=qwen2.5-coder:7b`, `coder-lite=qwen2.5-coder:3b` (+ `crowd-v1` via `-RouteCrowdV1`) | `<= 5,1 GiB` | Inférence HiveMind gratuite, parité dogfooding `#1318/#1323`, bench GWAYA `S2`/`S3` |
| **`sub4gb`** | `coder-lite=qwen3:4b`, `gemma-core=smollm3:3b` | `<= 3,1 GiB` | Routeur `< 4 Go` + Deep-Tree planner + juge *cross-family* (`#1303`) |
| **`qwen35`** | `qwen35-core=qwen3:8b` | `<= 5,6 GiB` | Raisonnement hybride (`reasoning_effort: "none"` via `#1316`) |
| **`bee-stars`** (`serve_bee.sh`) | `hivemind-bee-stars` (`llama.cpp` + `stars.gguf`) | `~5,0 GiB` | Expert astrophysique & mécanique symplectique (`deploy/rtx2070/serve_bee.sh`) |

## 6. File de demandes AgoraSwarmHermes
- [`docs/RTX2070_HIVEMIND_DEPLOY_AND_AGORA_DEMANDS_2026-12-28.md`](../../docs/RTX2070_HIVEMIND_DEPLOY_AND_AGORA_DEMANDS_2026-12-28.md)
- [`artifacts/experiments/RTX2070_AGORA_SWARM_DEMANDS_2026-12-28.json`](../../artifacts/experiments/RTX2070_AGORA_SWARM_DEMANDS_2026-12-28.json)
