# Guide de préparation GPU quantifié & optimisations HiveMind — Mistral 5 (`NemoChonk`)

> **Date :** 24 décembre 2026 · **Statut :** préparation **100 % CPU** (`0 MiB` VRAM sur la Tesla T4, aucun GPU provisionné pendant la stabilisation).
> **Code & CLI prêts à l'emploi :** `src/hivemind/jepa/mistral5_gpu_serving.py`, `scripts/prepare_mistral5_gpu_env.py`, `artifacts/experiments/E_MISTRAL5_GPU_SERVING_OPTIMIZATION_PLAN_2026-12-24.json`.
> **Garde-fou licence par défaut :** `SCIENTIFIC_RESEARCH_LOCAL_HARNESS` (écoute loopback `127.0.0.1:8099`, zéro exposition MaaS tierce §2i, conformité §3a + §2a).

---

## 1. Environnements GPU capables (avec quantification recommandée)

Tous les profils cloud imposent `--provisioning-model=SPOT` et arrêt automatique après 15 min d'inactivité (règle `AGENTS.md` : budget GCP `<= 150 USD/mois`, zéro daemon GPU On-Demand permanent).

| Profil `--profile` | Matériel GPU | Modèle & Quantification | Moteur | VRAM libre KV / Rollouts | Rollouts parallèles GWAYA max | MTP 3-tok | Usage recommandé |
|---|---|---|---|---|---|---|---|
| `rtx5090-32gb-128gb-hybrid` | `1× RTX 5090` (32 Go) + 128 Go DDR5 | Nano **`UD-Q4_K_XL`** (`49,71 GiB`) | `llama-server` (`--cpu-moe`) | `23,49 GiB` | **`16`** | Non | Poste volontaire **0 USD GCP**, fidélité Q4 (99,0 % KLD déclaré). |
| `dual-rtx3090-48gb` | `2× RTX 3090` (48 Go) + 64 Go RAM | Nano **`UD-Q2_K_XL`** (`35,69 GiB`) | `llama-server` (`--tensor-split 1,1`) | `6,01 GiB` | **`16`** | Non | 100 % résident en VRAM, 0 USD GCP. |
| `l40s-48gb-single` | `1× L40S` (48 Go, Spot) | Nano **`UD-Q2_K_XL`** (`35,69 GiB`) | `llama-server` (`q8_0` KV) | `6,01 GiB` | **`16`** | Non | Mono-GPU 48 Go FP8 (Spot éphémère). |
| `rtx-pro-6000-96gb` | `1× RTX PRO 6000` Blackwell (96 Go) | Nano **MXFP4 officiel** (`58,94 GiB`) | `vllm-mistral` (FP8 KV) | `25,96 GiB` | **`16`** | **Oui** | **Cible mono-GPU optimale** (MXFP4 natif + MTP 3 tokens + 64k ctx). |
| `h100-80gb-spot` | `1× H100` (80 Go, Spot) | Nano **MXFP4 officiel** (`58,94 GiB`) | `vllm-mistral` (FP8 KV) | `11,56 GiB` | **`16`** | **Oui** | Burst Spot référence officielle Mistral (arrêt auto 15 min). |
| `dgx-spark-128gb` | `1× DGX Spark GB10` (128 Go unifié) | Nano **`UD-Q4_K_XL`** (`49,71 GiB`) | `llama-server` (`q8_0` KV) | `63,99 GiB` | **`16`** | Non | Station unifiée de bureau, énorme marge long contexte (`64k–256k`). |
| `cluster-4xh200-flash-spot` | `4× H200` (564 Go, Spot batch) | **Flash-422B MXFP4** (`240,53 GiB`) | `vllm-mistral` (`TP=4`, FP8 KV) | `265,57 GiB` | **`16`** | **Oui** | Enseignant Frontier éphémère (synthèse E17 hors-ligne uniquement). |

---

## 2. Les 6 optimisations issues de tes travaux HiveMind intégrées

Chaque optimisation s'appuie directement sur un module réel du dépôt HiveMind :

1. **Cascade Junior T4 → Senior GPU (`gwaya2_jepax2_first_loop.py` + `junior_companion_backends.py`) :**
   - `Mistral5SeniorAdapter` implémente exactement le contrat `solve(task, reason)` de `FrontierStub` et se branche directement dans `RealBackend(frontier=Mistral5SeniorAdapter(...))`.
   - Le Compagnon Junior T4 (`qwen3.5:9b`, `MET` à `7,5 %` faux-`VERIFIED`) absorbe les ~35–65 % de tâches simples sans réveiller le GPU Senior.
2. **Routage latent JEPA-X² & contrôleur adaptatif de `reasoning_effort` (`jepa_x_specialist_router.py`) :**
   - `resolve_jepa_x_inference_route` identifie le domaine scientifique (sans modifier les 11 spécialistes enregistrés) et `select_adaptive_reasoning_effort()` règle dynamiquement `low` / `high` / `max` + `max_tokens` (2k / 4k / 8k) selon le domaine et le score de piège épistémique (`J_stp`).
   - **Bénéfice concret :** évite le défaut documenté de NemoChonk (*thinking cycles* / sur-réflexion inutile) en réservant `max` exclusivement au tour 2 de réparation ou aux risques épistémiques `>= 0,70`.
3. **Porte GWAYA fail-closed + réparation déterministe en 2 tours avec purge `<think>` (`gwaya_jepa_x2_bridge.py`) :**
   - Chaque sortie quantifiée (MXFP4, Q4, Q2) passe obligatoirement par `run_gwaya_ast_audit` (ZeroStubAudit) et un oracle de domaine optionnel (`oracle_verifier` : Lean 4, Qiskit, ASan, tests cachés).
   - En cas de rejet au tour 1, `strip_reasoning_trace()` **supprime la trace `<think>` précédente** (corrigeant le bug documenté de NemoChonk qui recopie sa réflexion en boucle) avant de construire le prompt de réparation via `build_jepa_x_turn2_repair_messages` et d'augmenter `reasoning_effort` d'un cran.
4. **Compression KV hybride sparse-MQA : FP8 actif aujourd'hui + E8/A2 pré-enregistré E11 (`hivemind/compress/kv_lattice.py`, `kv_page_codecs.py`, `HM-S10-05`) :**
   - Grâce aux seules `8/72` couches full sparse-MQA de Nano (`n_kv_heads = 1`, `head_dim = 256`), le cache KV + état GDP à **`32 768` tokens** ne pèse que :
     - **FP16 :** `512 MiB` (`256 MiB` KV + `256 MiB` état GDP)
     - **FP8 / `q8_0` (actif aujourd'hui) :** **`384 MiB`** (`128 MiB` KV + `256 MiB` GDP) → débloque jusqu'à **12 à 16 rollouts GWAYA en parallèle** (`GW-H1`) sur un seul GPU !
     - **Codec treillis `E8` / `A2` HiveMind (expérimental, en attente E11) :** `head_dim = 256` se découpe **exactement** en **`32` blocs `E8`** (dim 8) ou **`128` plans RoPE `A2`** (dim 2), réduisant le KV pur à `~56 MiB` à `3,5 bpd` (`+0,65 dB` NSM vs scalaire `Z` démontré dans `kv_lattice.py`). **Resté désactivé par défaut tant que E11 n'est pas clôturé.**
5. **Décodage spéculatif natif MTP profondeur 3 + adaptateurs LoRA `ker(V_0)` E8 (`nullspace_e8_codec.py`, Théorème T23) :**
   - Sur `vllm-mistral` (H100 / H200 / RTX PRO 6000), activation native `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` sans modèle brouillon externe.
   - Pour de futurs adaptateurs spécialisés (Lean 4 / Quantum / CWE), le codec **Isometric Null-Space `ker(V_0)` E8 LoRA** garantit `||(s·B·A_hat)·V_0^T||_F < 1e-12` (zéro oubli algébrique) et ~10–13× de compression sur le réseau de l'essaim.
6. **Récolte automatique de paires Near-Miss DPO / E17 Good-View (`build_gwaya_dpo_preference_pair`, `nearmiss_dpo_objective.py`) :**
   - Chaque tâche résolue par Mistral 5 Senior (`verified=True`) face à un échec non-stub du Junior (`junior_code`) produit automatiquement une paire DPO dédupliquée par `pair_sha256` sous la clause **Section 3(a) (recherche & fine-tuning interne)**, prête pour distiller les gains CWE/Quantum/Science vers les modèles compacts sur T4 et RTX 2070 !

---

## 3. Commandes prêtes à l'emploi (quand un GPU capable est disponible)

### Générer le script de lancement prêt à exécuter pour ton GPU
```bash
# Exemple 1 : RTX PRO 6000 (96 Go) — MXFP4 officiel + MTP 3 tokens + FP8 KV
uv run python scripts/prepare_mistral5_gpu_env.py \
  --profile rtx-pro-6000-96gb \
  --emit-shell-script /tmp/launch_mistral5_pro6000.sh

# Exemple 2 : 1x RTX 5090 (32 Go) + 128 Go DDR5 — UD-Q4_K_XL hybride MoE
uv run python scripts/prepare_mistral5_gpu_env.py \
  --profile rtx5090-32gb-128gb-hybrid \
  --emit-shell-script /tmp/launch_mistral5_5090.sh

# Exemple 3 : 1x H100 (80 Go, Spot) — burst scientifique temporaire
uv run python scripts/prepare_mistral5_gpu_env.py \
  --profile h100-80gb-spot \
  --emit-shell-script /tmp/launch_mistral5_h100_spot.sh
```

### Brancher directement dans le Compagnon Junior / boucle GWAYA v2 + JEPA-X²
```python
from hivemind.jepa.mistral5_feasibility import DeploymentMode
from hivemind.jepa.mistral5_gpu_serving import Mistral5SeniorAdapter

senior = Mistral5SeniorAdapter(
    endpoint_url="http://127.0.0.1:8099/v1/chat/completions",
    model_name="mistralai/NemoChonk-Nano-95B-A7B-Preview",
    deployment_mode=DeploymentMode.SCIENTIFIC_RESEARCH_LOCAL_HARNESS,
    max_turns=2,
)
# Compatible 1:1 avec RealBackend(frontier=senior) et Gwaya2JepaX2FirstLoop !
```

---

## 4. Transparence & limites
- Ce guide et le plan scellé sont **générés à 100 % sur CPU** : aucun serveur `vllm` / `llama-server` n'a été lancé et `0 MiB` VRAM T4 n'a été touché.
- L'accélération réelle de MTP (3 tokens), du contrôleur adaptatif `reasoning_effort` et du codec treillis KV `E8/A2` (E11) doit être mesurée empiriquement sur le GPU cible (protocole `M5-0` / `M5-1` avant toute promotion).
- Le verrou licence refuse en **fail-closed** toute tentative de démarrage avec `--expose-raw-third-party-api` ou `--deployment-mode third_party_self_hosted_maas` sans `--has-commercial-license`.
