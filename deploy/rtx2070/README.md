# Déploiement HiveMind + AgoraSwarmHermes sur RTX 2070 (`8 GiB`, Turing `sm_75`, `0 USD/h` GCP)

Ce répertoire regroupe le kit complet pour connecter votre **NVIDIA RTX 2070 (`8 192 MiB`)** à **HiveMind OpenRouter** (en tant que producteur / prosumer) et à **AgoraSwarmHermes (`ASH v1.0.0` via AMCP sur GCS)**, afin de décharger la Tesla T4 Spot GCP (`budget <= 150 USD/mois`).

## 1. Contraintes matérielles RTX 2070 (`sm_75`) & leçons intégrées (`#1316`, `#1318`, `#1323`)
- **Enveloppe VRAM sûre** : **`<= 6 656 MiB`** utilisés (`--min-free-vram-mib 1536` préserve `>= 1,5 GiB` pour l'OS / l'affichage / WDDM).
- **Contexte obligatoire `8 192` tokens** : démarrer Ollama avec **`OLLAMA_CONTEXT_LENGTH=8192`** et **`OLLAMA_MAX_LOADED_MODELS=1`**. Sans cela, l'endpoint OpenAI d'Ollama tronque silencieusement à `4 096` tokens (HTTP 200 sans erreur, constat `#1318`) ; grâce à `#1323`, l'agent producteur remonte automatiquement `context_length` depuis `/api/ps` et le gateway refuse toute requête qui ne rentre pas.
- **Turing `sm_75`** : **pas de FP8** (GGUF `Q4_K_M` / `Q8_0` ou `float16` uniquement).
- **Sécurité** : ne jamais exposer Ollama (`127.0.0.1:11434`) sur Internet. Pointez votre tunnel HTTPS (`cloudflared`, Tailscale Funnel ou Caddy) uniquement vers le **Producer Shield** sur `127.0.0.1:8787`.

## 2. Préparation unique de la machine RTX 2070

### A. Configurer Ollama à `8 192` tokens & télécharger un profil
```bash
# Linux (systemd override) ou environnement avant `ollama serve` :
export OLLAMA_CONTEXT_LENGTH=8192
export OLLAMA_MAX_LOADED_MODELS=1

# Profil "coder" (recommandé : <= 5,1 GiB, couvre HiveMind coder + GWAYA S2/S3)
ollama pull qwen2.5-coder:1.5b-instruct
ollama pull qwen2.5-coder:3b-instruct
ollama pull qwen2.5-coder:7b-instruct

# Optionnel — Profil "sub4gb" (#1303 Deep-Tree + juge cross-family, <= 3,1 GiB)
ollama pull qwen3:4b
ollama pull smollm3:3b
```

### B. Connecter **AgoraSwarmHermes** (`AMCP Solution A` via GCS)
```bash
git clone https://github.com/xaviercallens/AgoraSwarmHermes.git && cd AgoraSwarmHermes
uv sync -p 3.11
mkdir -p ~/.agora && chmod 700 ~/.agora
gcloud secrets versions access latest --secret=agora-amcp-share-key \
  --project=gen-lang-client-0625573011 --billing-project=gen-lang-client-0625573011 --quiet > ~/.agora/share.key
chmod 600 ~/.agora/share.key
export AGORA_SHARE_KEY_FILE=~/.agora/share.key
export AGORA_SHARE_TRANSPORT=gcs
export AGORA_SHARE_INBOX=~/.agora/inbox

# Lire les demandes publiées pour la RTX 2070
./bin/agora-share-remote inbox --since 2026-12-28
```

### C. Démarrer le nœud producteur **HiveMind** (`Shield :8787` + `Agent`)
```bash
cd HiveMind
export HIVEMIND_API_KEY="hm-VOTRE_CLE_PRODUCTEUR"
export HIVEMIND_ENDPOINT_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export HIVEMIND_PUBLIC_ENDPOINT="https://votre-tunnel-rtx2070.example.com"  # -> http://127.0.0.1:8787

# Vérification à blanc (0 GPU, 0 réseau)
bash deploy/rtx2070/start_rtx2070_hivemind_node.sh --profile coder --dry-run

# Démarrage réel
bash deploy/rtx2070/start_rtx2070_hivemind_node.sh --profile coder
```

## 3. Profils disponibles (`start_rtx2070_hivemind_node.sh`)

| Profil | Modèles servis (`catalog.py`) | Pic VRAM estimé | Usage prioritaire |
| :--- | :--- | ---: | :--- |
| **`coder`** *(défaut)* | `coder=qwen2.5-coder:7b-instruct`, `coder-lite=qwen2.5-coder:3b-instruct` | `<= 5,1 GiB` | Inférence HiveMind gratuite, parité dogfooding `#1318/#1323`, bench GWAYA `S2`/`S3` |
| **`sub4gb`** | `coder-lite=qwen3:4b`, `gemma-core=smollm3:3b` | `<= 3,1 GiB` | Routeur `< 4 Go` + Deep-Tree planner + juge *cross-family* (`#1303`) |
| **`qwen35`** | `qwen35-core=qwen3:8b` | `<= 5,6 GiB` | Raisonnement hybride (`reasoning_effort: "none"` via `#1316`) |
| **`bee-stars`** (`serve_bee.sh`) | `hivemind-bee-stars` (`llama.cpp` + `stars.gguf`) | `~5,0 GiB` | Expert astrophysique & mécanique symplectique (`deploy/rtx2070/serve_bee.sh`) |

## 4. File de demandes AgoraSwarmHermes pour cette RTX 2070
Voir le manifeste scellé et le dossier détaillé :
- [`docs/RTX2070_HIVEMIND_DEPLOY_AND_AGORA_DEMANDS_2026-12-28.md`](../../docs/RTX2070_HIVEMIND_DEPLOY_AND_AGORA_DEMANDS_2026-12-28.md)
- [`artifacts/experiments/RTX2070_AGORA_SWARM_DEMANDS_2026-12-28.json`](../../artifacts/experiments/RTX2070_AGORA_SWARM_DEMANDS_2026-12-28.json)
