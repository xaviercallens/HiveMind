<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# JEPA-LeanLM — Guide de Déploiement CPU (Ollama Local) & GCP Cloud Run Scale-to-Zero (`minScale = 0`)

> **Bilingual Operator & Validation Guide (FR / EN)**  
> **Validation Receipt (CPU-Only, `0 MiB` GPU VRAM):** [`JEPA_LEANLM_OLLAMA_CPU_VALIDATION_RECEIPT.json`](../artifacts/experiments/JEPA_LEANLM_OLLAMA_CPU_VALIDATION_RECEIPT.json)  
> **Local CPU Script:** [`scripts/deploy_jepa_leanlm_local_cpu.sh`](../scripts/deploy_jepa_leanlm_local_cpu.sh) · **Validation Harness:** [`scripts/validate_jepa_leanlm_ollama_cpu.py`](../scripts/validate_jepa_leanlm_ollama_cpu.py) · **GCP Cloud Run Bundle:** [`deploy/gcp_jepa_leanlm_cpu/`](../deploy/gcp_jepa_leanlm_cpu/)

---

## 1. Architecture & Modèles Ollama CPU Publiés

| Tag Ollama Local | Dépôt Hugging Face GGUF | Taille Disque | RAM Requise (`num_ctx=2048`) | Usage Recommandé |
| :--- | :--- | :---: | :---: | :--- |
| **`jepa-leanlm:v3`** / **`jepa-leanlm:v2`** | `hf.co/callensxavier/jepa-leanlm-v3-1.5b-gguf` (`Run8A 1.54B Q8_0`) | `1,57 Go` | `~2,4 Go` | Réponse rapide CPU & profil GCP Cloud Run `4 GiB` (`--profile 1.5b`) |
| **`jepa-leanlm-7b:v3`** / **`jepa-leanlm:latest`** | `hf.co/callensxavier/jepa-leanlm-v3-7b-gguf` (`Run8D 7.6B P0-Kernel-GRPO Q4_K_M`) | `4,47 Go` | `~5,7 Go` | Tactiques Lean 4 concises (`3,00x` Base sur MiniF2F), PC local `>= 8 Go` RAM ou Cloud Run `8 GiB` (`--profile 7b`) |

> **Discipline obligatoire (`HM-S36-01` & Audit Tri-Axial) :**
> 1. Toujours appeler Ollama en mode **complétion brute** (`"raw": true`, `"num_gpu": 0`) avec un prompt se terminant par ````lean4\nimport Mathlib\n\n<signature> := by\n  ```` et `"stop": ["```", "\n\ntheorem ", "\n\nlemma ", "\n#"]`.
> 2. Toujours compiler la preuve candidate avec le noyau déterministe `lake env lean` (`0 sorry`) et l'audit Tri-Axial (`audit_comparator_and_nanoda_safety`) ; en cas d'erreur, utiliser `POST /v2/jepa-x/repair-prompt` pour la réparation au Tour 2.

---

## 2. Déploiement Local sur CPU (Machine Personnelle & Session Locale `agy`)

### Une seule commande (Linux / macOS)
```bash
# Détecte automatiquement la RAM (>= 8 Go -> 7.6B Q4_K_M ; sinon 1.54B Q8_0),
# démarre Ollama en CPU pur (127.0.0.1:11434, OLLAMA_NUM_GPU=0), tague les alias
# et lance la passerelle FastAPI JEPA-LeanLM sur 127.0.0.1:8094 :
./scripts/deploy_jepa_leanlm_local_cpu.sh --profile auto
```

Options disponibles :
- `./scripts/deploy_jepa_leanlm_local_cpu.sh --profile 7b` (force le 7.6B Q4_K_M)
- `./scripts/deploy_jepa_leanlm_local_cpu.sh --profile 1.5b --no-fastapi` (Ollama CPU seul sur `:11434`)

### Utilisation API (Ollama `:11434` & FastAPI `:8094` / Cloud Run HTTPS)

```bash
# A. Complétion tactique directe sur Ollama CPU (127.0.0.1:11434)
curl -s http://127.0.0.1:11434/api/generate -d '{
  "model": "jepa-leanlm-7b:v3",
  "prompt": "Complete the following Lean 4 proof using only valid Lean 4 tactics (no sorry, no admit).\n\n```lean4\nimport Mathlib\n\ntheorem dyadic_shell_flux_telescope (f0 f1 f2 : ℝ) : (f0 - f1) + (f1 - f2) = f0 - f2 := by\n  ",
  "raw": true,
  "stream": false,
  "keep_alive": "2m",
  "options": {
    "temperature": 0.05,
    "num_gpu": 0,
    "num_ctx": 2048,
    "num_predict": 64,
    "stop": ["```", "\n\ntheorem ", "\n\nlemma ", "\n#"]
  }
}'

# B. Endpoint FastAPI / Cloud Run (récupération + preuve + Audit Tri-Axial)
curl -s -X POST http://127.0.0.1:8094/v2/jepa/prove \
  -H "Content-Type: application/json" \
  -d '{
    "target_signature": "theorem nat_add_zero_eq (a b : Nat) (h : a = b) : a + 0 = b",
    "use_ollama": true,
    "prover_tier": "v2"
  }'

# C. API compatible OpenAI (VS Code Continue.dev / Lean Copilot / agy)
curl -s -X POST http://127.0.0.1:8094/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "jepa-leanlm:v2",
    "messages": [{"role": "user", "content": "theorem prop_and_swap (P Q : Prop) (h : P ∧ Q) : Q ∧ P"}],
    "options": {"use_ollama": true, "prover_tier": "v2"}
  }'
```

---

## 3. Résultats Mesurés des Tests de Validation CPU (`2026-12-14`, 2 vCPU, `7,8 Gio` RAM)

Tous les chiffres ci-dessous proviennent du reçu scellé [`JEPA_LEANLM_OLLAMA_CPU_VALIDATION_RECEIPT.json`](../artifacts/experiments/JEPA_LEANLM_OLLAMA_CPU_VALIDATION_RECEIPT.json) (`SHA-256: 6c986edd00cca38b...`, exécuté via `CUDA_VISIBLE_DEVICES="" uv run python scripts/validate_jepa_leanlm_ollama_cpu.py`) :

| Modèle CPU (`num_gpu=0`) | Débit Moyen (2 vCPU) | Latence à Froid | Latence à Chaud (5 tâches) | Sorties Non Vides | Audit Tri-Axial |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`jepa-leanlm:v3`** (`1.54B Q8_0`, `1,57 Go`) | **`8,14 tok/s`** | `30,6 s` | `1,7 s – 7,9 s` | `5 / 5` | `5 / 5` (`100 %`) |
| **`jepa-leanlm-7b:v3`** (`7.6B Q4_K_M`, `4,47 Go`) | **`3,28 tok/s`** | `45,3 s` | `5,9 s – 8,5 s` | `5 / 5` | `5 / 5` (`100 %`) |

- **Contrôles adverses Tri-Axial (`5 / 5` = `100 %` rejetés) :** `sorry`, `admit`, `axiom` personnalisé, `native_decide`, et `vacuous_true_conclusion` sont tous bloqués de manière déterministe.
- **Passerelle FastAPI `:8094` :** `/v2/health` = `ok` (`160` théorèmes `hivemind_spec_lean4` indexés), `/v2/jepa/prove` (`use_ollama: true`, `prover_tier: "v2"`) = `14,2 s`, `audit_passed: true`.
- **Observations honnêtes (*Opposite Findings*) :**
  - Le `7.6B` produit des tactiques courtes et propres (`rw [← h]`, `simp [sub_add_cancel]`, `simp [pow_two]`, `simp [h]`), mais a émis un commentaire placeholder (`-- Your code here`) sur `lean_prop_and_comm`.
  - Le `1.54B` a prouvé `prop_and_swap` (`simp [and_comm]`), mais a halluciné des noms de lemmes sur des énoncés plus longs (`dx_dyadic_shell_eq_dx_dyadic_shell`).
  - **Conclusion opérationnelle :** ne jamais faire confiance à une sortie sans compilation `lake env lean` (`0 sorry`) + boucle de réparation Tour 2 (`/v2/jepa-x/repair-prompt`).

---

## 4. Déploiement GCP Cloud Run avec Réplication Minimale `0` & Autoscaler (`gen-lang-client-0625573011`)

Le bundle [`deploy/gcp_jepa_leanlm_cpu/`](../deploy/gcp_jepa_leanlm_cpu/) applique strictement les règles FinOps de [`AGENTS.md`](../AGENTS.md) §2 (budget cible `<= 150 USD/mois`, **0 USD/mois au repos**) :

| Paramètre Knative / Cloud Run | Profil `1.5b` (Défaut, Recommandé) | Profil `7b` | Garantie FinOps (`AGENTS.md`) |
| :--- | :---: | :---: | :--- |
| **`minScale` (`--min-instances`)** | **`0`** | **`0`** | **0 réplica au repos = `$0,00/mois` hors requêtes** |
| **`maxScale` (`--max-instances`)** | **`2`** | **`1`** | Plafond strict anti-burst crawlers |
| **Facturation CPU** | `--cpu-throttling` | `--cpu-throttling` | Facturation uniquement à la requête active |
| **Startup Boost & Env** | `--cpu-boost` + `gen2` | `--cpu-boost` + `gen2` | Réveil rapide `0 → 1` (GGUF pré-embarqué dans l'image Docker) |
| **Ressources / Concurrence** | `4 vCPU`, `4 GiB`, `concurrency=4` | `4 vCPU`, `8 GiB`, `concurrency=2` | Zéro GPU L4 / zéro TPU On-Demand / zéro IP statique |
| **Artifact Registry Cleanup** | `keepCount: 2`, `> 7j` supprimé | `keepCount: 2`, `> 7j` supprimé | Zéro dérive de stockage d'images |

### Commandes de Déploiement GCP (depuis un poste authentifié `gcloud auth login`)

```bash
# 1. Vérifier le plan de déploiement sans toucher à GCP (--dry-run) :
./deploy/gcp_jepa_leanlm_cpu/deploy.sh --dry-run --profile 1.5b
./deploy/gcp_jepa_leanlm_cpu/deploy.sh --dry-run --profile 7b

# 2. Déployer le service Cloud Run `jepa-leanlm-cpu` (min-instances=0, autoscaler Knative) :
gcloud auth login
gcloud config set project gen-lang-client-0625573011
./deploy/gcp_jepa_leanlm_cpu/deploy.sh --profile 1.5b
# (ou --profile 7b pour la version 7.6B Q4_K_M 8 GiB, max-instances=1)
```

Une fois déployé, le script affiche automatiquement l'URL HTTPS publique (`https://jepa-leanlm-cpu-<hash>-uc.a.run.app`) ainsi que les commandes `curl` `/v2/health` et `/v2/jepa/prove`.
