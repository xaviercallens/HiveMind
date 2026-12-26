# Étude d'intégration — Mistral 5 (`NemoChonk`) & Mistral Discovery dans HiveMind (T4, RTX, macOS 32 Go Unifié & Mode Recherche Scientifique)

> **Date :** 24 décembre 2026 · **Statut :** étude d'ingénierie et pré-analyse **100 % CPU** (`0 MiB` VRAM sur la Tesla T4, `0 USD` GCP, aucun run GPU lancé pendant la stabilisation).
> **Sources vérifiées :** cartes modèles, `params.json`, tailles exactes des blobs safetensors/GGUF/MLX et `LICENSE.md` récupérés sur Hugging Face (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `mistralai/NemoChonk-Flash-422B-A24B-Preview`, `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, `AtomicChat/NemoChonk-Nano-95B-A7B-GGUF`, variantes MLX `TokenAI-zer`/`dsif2012`), annonce **Mistral Discovery** (22 déc. 2026).
> **Code & reçu scellé associés :** `src/hivemind/jepa/mistral5_feasibility.py`, `scripts/audit_mistral5_hivemind_fit.py`, `artifacts/experiments/E_MISTRAL5_NEMOCHONK_CPU_FEASIBILITY_2026-12-24.json`.

---

## 1. Synthèse exécutive (verdict franc)

1. **Sur la GCP Tesla T4 (`socreateai-agora-hermes-node1`, 15 360 MiB VRAM, plancher `4 300 MiB` `AGENTS.md`, ~30 Go RAM, Turing SM 7.5) :**
   - **NON pour les poids locaux.** Ni `NemoChonk-Nano-95B` (`58,94 GiB` officiel / `49,71 GiB` `UD-Q4_K_XL`) ni `NemoChonk-Flash-422B` (`240,53 GiB`) ne tiennent en VRAM T4 (`10,36 GiB` utilisables) ni proprement dans les ~30 Go de RAM hôte en Q4. Même le GGUF 2-bit extrême (`UD-IQ2_XXS`, `24,92 GiB`) saturera la RAM hôte et dégrade la précision syntaxique/logique nécessaire au vérifieur GWAYA.
   - **Décision T4 :** conserver **`qwen3.5:9b`** (`6 293 MiB`, `25 tok/s`, `MET` à `7,5 %` faux-`VERIFIED`, `#1265`, Bio `PASS 26/40`, Quantum run 2 `PASS 14/40`, `#1270`) + juges **JEPA-X² DPO v4** comme **Compagnon Junior (Tier 1)**.
2. **Sur une station locale RTX 2070 (8 Go) ou RTX 3060 (12 Go) + `>= 64 GiB` de RAM système :**
   - **OUI pour `NemoChonk-Nano-95B-A7B` (`UD-Q4_K_XL`, `49,71 GiB`) en offload hybride MoE GPU+CPU (`llama.cpp`) comme Enseignant Senior open-weight asynchrone (Tier 2, 0 USD GCP) !**
   - L'architecture hybride **GDP linear attention + seulement `8 / 72` couches sparse-MQA (`n_kv_heads = 1`, `head_dim = 256`)** produit un cache KV minuscule (`~64 MiB` à `8k` en FP16 + `~256 MiB` d'état GDP) et **n'active que `6,7B` paramètres par token** (`~3,5–4,5 Go` lus par token en Q4 → plafond analytique bande passante mémoire **`~7–11 tok/s` en DDR4** et **`~11–18 tok/s` en DDR5**, **à mesurer réellement**).
3. **Sur macOS Apple Silicon 32 Go de RAM unifiée (M1/M2/M3/M4 Pro/Max — même lent, via quantification) :**
   - **OUI pour `NemoChonk-Nano-95B-A7B` en mode recherche scientifique asynchrone / batch (`0 USD` cloud), via deux compromis clairement distincts (jamais en MLX natif qui requiert `>= 48–64 Go`, et jamais pour `Flash-422B`) :**
     - **Voie A — Zéro swap SSD en RAM unifiée (quantification extrême 1–2 bits) :** `UD-IQ2_XXS` (`24,92 GiB`, `Code top-1` déclaré Unsloth `89,2 %`) ou `IQ1_S` (`22,27 GiB`, expérimental, fort risque de troncature) tiennent dans les `~26–27 GiB` utiles de RAM unifiée via `llama.cpp` (split Metal+CPU par défaut, ou 100 % Metal avec `sudo sysctl iogpu.wired_limit_mb=27648` ; plafond analytique `~17–57 tok/s`, **non mesuré**). **Condition impérative :** chaque sortie passe par la porte déterministe **GWAYA fail-closed** pour absorber les erreurs de syntaxe/logique induites par le 1–2 bits.
     - **Voie B — Haute fidélité Q2/Q4 lente par streaming NVMe `mmap` (`llama.cpp --mmap`) :** `UD-Q2_K_XL` (`35,69 GiB`, `Code top-1` déclaré `94,6 %`) ou `UD-Q4_K_XL` (`49,71 GiB`, `Code top-1` déclaré `99,0 %`) gardent l'ancre dense/attention/KV (`~4,1 GiB`) + `~21 GiB` d'experts chauds en cache RAM et streament les `10–25 GiB` d'experts froids depuis le SSD NVMe (**`~0,64–1,93 tok/s`** en `UD-Q2_K_XL`, **`~0,29–0,83 tok/s`** en `UD-Q4_K_XL`, bornes analytiques non mesurées). **Trop lent pour le chat interactif, mais tout à fait exploitable en lot scientifique nocturne** (~15–60 min pour une trace de raisonnement de 1 000 tokens, vérifiée par Lean 4 / Qiskit / ASan).
4. **Mode dédié « Recherche Scientifique Uniquement » (`SCIENTIFIC_RESEARCH_LOCAL_HARNESS`) & respect de la licence Mistral 5 :**
   - **OUI, nous pouvons proposer Mistral 5 Nano dans HiveMind en mode *Scientifique / Recherche Uniquement*** sous la **`Mistral 5 Ecosystem Open-Weight License`** (§3a recherche/évaluation interne + §2a harnais applicatif embarqué non-MaaS, revenu `<= 1 Md USD`), **à condition stricte de maintenir un verrou fail-closed empêchant toute exposition d'API brute tierce (MaaS §2i)** : exécution locale sur la machine du chercheur (Mac 32 Go+ / station RTX) ou strictement embarquée derrière les vérificateurs scientifiques GWAYA (Lean 4, Quantum, Bio, CWE), **jamais** comme endpoint public `/v1/chat/completions` auto-hébergé dans `hivemind-openrouter`.
   - Pour des appels distants à la demande (y compris `Flash-422B`), le **relais API** vers Mistral API (`~0,105 USD/M` input, `~0,30 USD/M` output pour Nano en preview) ou OpenRouter reste explicitement autorisé (§2b / §3b) avec `0 MiB` VRAM T4.

---

## 2. Spécifications techniques vérifiées (HF `params.json` & blobs, 24 déc. 2026)

| Caractéristique | `NemoChonk-Nano-95B-A7B-Preview` | `NemoChonk-Flash-422B-A24B-Preview` | Impact HiveMind |
|---|---|---|---|
| **Paramètres totaux / actifs** | **`95,2B` / `6,7B`** | **`422,1B` / `24,1B`** | Seuls `6,7B` actifs sur Nano → offload CPU RAM ou SSD `mmap` envisageable |
| **Couches & pattern hybride** | `72` couches : **`8` sparse-MQA (`*`)** + GDP linear (`M`) + MoE (`E`) | `92` couches : **`12` sparse-MQA (`*`)** + GDP linear + MoE | Cache KV minuscule (`n_kv_heads = 1`, `head_dim = 256`) |
| **Experts MoE** | `512` routés MXFP4 (**top-10**) + `1` partagé (`latent=768`) | `512` routés MXFP4 (**top-10**) + `1` partagé (`latent=1536`) | Granularité fine adaptée à l'offload sélectif / cache page OS |
| **Cache KV à `8 192` tokens** | **`64 MiB` (FP16) / `32 MiB` (FP8)** + `~256 MiB` état GDP | **`96 MiB` (FP16) / `48 MiB` (FP8)** + `~512 MiB` état GDP | ~97k tokens/Go : long contexte possible même sur 32 Go unifié |
| **Multimodalité & MTP** | Vision 30 couches (`1540×1540`, `mmproj 3,11 GiB`) + **MTP 3 tokens** | Vision 30 couches (`1540×1540`) + **MTP 3 tokens** | Sur Mac 32 Go : désactiver Vision (`mmproj`) pour préserver `3,1 GiB` |
| **Effort de raisonnement** | `low` / `high` (défaut) / `max` | `low` / `high` (défaut) / `max` | `low` recommandé en `mmap` lent sur Mac 32 Go avant escalade `high` |
| **Taille officielle safetensors** | **`58,94 GiB`** (4 shards, MXFP4+BF16) | **`240,53 GiB`** (13 shards, MXFP4+BF16) | Full-GPU : `1×H100/H200` ou Mac `96+ Go` (Nano) ; `8×H100` / Mac `512 Go` (Flash) |
| **Quantifications mesurées (GGUF / MLX)** | `IQ1_S` **`22,27 GiB`**, `UD-IQ2_XXS` **`24,92 GiB`** (`89,2 %` code), `UD-Q2_K_XL` **`35,69 GiB`** (`94,6 %`), MLX `oQ2e` `36,0 GiB`, `UD-Q3_K_XL` `46,48 GiB` (`98,0 %`), `UD-Q4_K_XL` **`49,71 GiB`** (`99,0 %`) | `IQ1_S` (`Xylolabs`) `85,40 GiB`, Q4 est. ~`220 GiB` | Échelle complète couvrant Mac 32 Go (1–2b RAM ou Q2/Q4 `mmap`), RTX 64 Go et Mac 64 Go |
| **Benchmarks publiés (non re-mesurés ici)** | Intelligence `35,6`, **Cyber `64,4` (CWE-Bench `#1` : `68,3`)**, **Terminal-Bench-Science `18,1`**, CritPt Hard `40,0` | Intelligence `40,4`, **Coding Agent `43,1`**, **Cyber `65,0`**, **Terminal-Bench-Science `22,9`**, **CritPt Hard `53,5`** | Très forte complémentarité sur **Sécurité (CWE)** et **Science** |

*(Note méthodologique : tous les scores de benchmarks et métriques KLD Unsloth ci-dessus sont déclarés par les éditeurs et ne sont **pas** encore reproduits dans le harnais HiveMind.)*

---

## 3. Matrice de faisabilité matérielle (calculée sur CPU par `mistral5_feasibility.py`)

Plafonds `tok/s` ci-dessous = **bornes analytiques bande-passante mémoire/SSD (non mesurées)** ; toute promotion exige une mesure réelle.

### 3.1 Plateformes NVIDIA (GCP T4 & Stations RTX)

| Profil matériel HiveMind | Modèle / Quant | Verdict | VRAM GPU requise / dispo | RAM CPU requise / dispo | Débit théorique (non mesuré) | Recommandation |
|---|---|---|---|---|---|---|
| **GCP Spot T4** (`15,36 Go`, plancher `4,3 Go`, `30 Go` RAM) | Nano `UD-Q4_K_XL` (`49,7 GiB`) | **`INFEASIBLE`** | `4 220 / 11 060 MiB` | **`45,9 / 24,0 GiB`** | `0` | **Refusé.** Garder `qwen3.5:9b` sur T4. |
| **GCP Spot T4** | Nano `UD-IQ2_XXS` (`24,9 GiB`) | **`MARGINAL_LOW_BIT_NOT_RECOMMENDED`** | `4 220 / 11 060 MiB` | `21,1 / 24,0 GiB` | `~4–6 tok/s` | **Déconseillé** (risque OOM + dégradation 2-bit sur GWAYA). |
| **RTX 2070 (8 Go) + 32 GiB DDR4** | Nano `UD-Q4_K_XL` (`49,7 GiB`) | **`INFEASIBLE`** | `4 220 / 7 168 MiB` | **`45,9 / 26,0 GiB`** | `0` | RAM insuffisante pour Q4 en RAM (passer à 64 GiB RAM). |
| **RTX 2070 (8 Go) + 64 GiB DDR4** | Nano `UD-Q4_K_XL` (`49,7 GiB`) | **`FIT_HYBRID_MOE_OFFLOAD`** | **`4 220 / 7 168 MiB`** | **`45,9 / 56,0 GiB`** | `~7–11 tok/s` | **Viable en Enseignant Senior asynchrone local (`0 USD` GCP).** |
| **RTX 3060 (12 Go) + 64 GiB DDR5** | Nano `UD-Q4_K_XL` (`49,7 GiB`) | **`FIT_HYBRID_MOE_OFFLOAD`** | **`4 220 / 10 752 MiB`** | **`45,9 / 56,0 GiB`** | `~11–18 tok/s` | **Cible locale optimale (coût/latence/qualité).** |
| **Volontaire RTX 5090 (32 Go) + 128 GiB DDR5** | Nano `UD-Q4_K_XL` (`49,7 GiB`) | **`FIT_HYBRID_MOE_OFFLOAD`** | `4 188 / 30 720 MiB` | `45,9 / 116,0 GiB` | `~13–21 tok/s` | **Nœud communautaire Senior haute vitesse (FP4 natif Blackwell).** |
| **Tous les profils ci-dessus** | Flash `422B` Q4 (~`220 GiB`) | **`INFEASIBLE`** | `10 108 MiB` | **`210,7 GiB`** | `0` | **API d'escalade uniquement** (ou serveur `>= 256 GiB` RAM / multi-GPU). |

### 3.2 Extension macOS Apple Silicon (32 Go de RAM unifiée + référence 64 Go)

Particularités critiques de macOS Apple Silicon (M1/M2/M3/M4 Pro/Max) :
1. **Pool mémoire unique :** la VRAM Metal et la RAM système partagent les mêmes `32 GiB` physiques — ils ne s'additionnent pas.
2. **Plafond Metal filaire par défaut (`~67 %` ≈ `21,33 GiB` sur 32 Go) :** sans réglage noyau, macOS refuse d'allouer plus de `~21,3 GiB` en mémoire GPU filaire (`iogpu.wired_limit_mb`). Deux contournements existent pour un poste dédié à la recherche :
   - **Split Metal + CPU unifié (`llama.cpp --cpu-moe` / `-ngl`)** : garde l'ancre attention/dense/KV (`~4,1 GiB`) sur Metal et les experts routés en RAM unifiée paginable, contournant la limite Metal sans `sudo` ni swap SSD jusqu'à `~26 GiB` utiles.
   - **Relèvement temporaire `sudo sysctl iogpu.wired_limit_mb=27648` (`27 GiB`)** : réservé aux sessions batch dédiées (applications bureautiques fermées) pour charger `IQ1_S` ou `UD-IQ2_XXS` entièrement sur Metal.
3. **Quantification vs streaming SSD NVMe `mmap` :**

| Profil macOS Apple Silicon | Quantification Nano / Flash | Verdict | Metal / RAM / Débordement SSD | Débit analytique (non mesuré) | Usage scientifique recommandé |
|---|---|---|---|---|---|
| **Mac 32 Go (défaut Metal `21,3 GiB`)** | Nano `IQ1_S` (`22,27 GiB`, 1,92 bpw) | **`MARGINAL_LOW_BIT_NOT_RECOMMENDED`** | `4,12 GiB` Metal + `18,96 GiB` RAM + **`0 GiB` SSD** | `~19–31 tok/s` | **Expérimental 0-swap**, fort risque KLD/boucles → uniquement derrière GWAYA fail-closed. |
| **Mac 32 Go (défaut Metal `21,3 GiB`)** | Nano `UD-IQ2_XXS` (`24,92 GiB`, 2,14 bpw) | **`MARGINAL_LOW_BIT_NOT_RECOMMENDED`** | `4,12 GiB` Metal + `21,61 GiB` RAM + **`0 GiB` SSD** | `~17–28 tok/s` | **Meilleur compromis 0-swap sur 32 Go** (très serré, fermer apps) ; code `89,2 %` déclaré → GWAYA obligatoire. |
| **Mac 32 Go (`wired_limit_mb=27648`)** | Nano `UD-IQ2_XXS` (`24,92 GiB`, 2,14 bpw) | **`MARGINAL_LOW_BIT_NOT_RECOMMENDED`** | `25,73 GiB` Metal + **`0 GiB` SSD** | `~33–51 tok/s` | **100 % Metal 0-swap** sur Mac 32 Go dédié ; toujours filtré fail-closed par GWAYA. |
| **Mac 32 Go (défaut ou tuné)** | Nano `UD-Q2_K_XL` (`35,69 GiB`, 3,07 bpw) | **`FIT_SLOW_SSD_MMAP_RESEARCH_ONLY`** | `4,12 GiB` Metal + `~21 GiB` cache RAM + **`10–11 GiB` SSD `mmap`** | **`~0,64–1,93 tok/s`** | **Meilleur compromis qualité/lenteur en batch scientifique** (`94,6 %` code déclaré, ~10–25 min / 1k tokens). |
| **Mac 32 Go (défaut ou tuné)** | Nano `UD-Q4_K_XL` (`49,71 GiB`, 4,28 bpw) | **`FIT_SLOW_SSD_MMAP_RESEARCH_ONLY`** | `4,12 GiB` Metal + `~21 GiB` cache RAM + **`24–25 GiB` SSD `mmap`** | **`~0,29–0,83 tok/s`** | **Batch nocturne haute fidélité Q4** (`99,0 %` code déclaré, ~20–60 min / 1k tokens ; surveiller usure SSD NVMe). |
| **Mac 32 Go (défaut ou tuné)** | Nano **MLX** `oQ2e` / 2-bit (`36,0 GiB`) | **`INFEASIBLE`** | Résidence Metal requise (pas de `mmap` experts) | `0` | **Refusé sur 32 Go** (swap massif / OOM ; MLX requiert `>= 48–64 Go`). |
| **Mac 64 Go (référence M-Max)** | Nano `UD-Q4_K_XL` (`49,71 GiB`) | **`FIT_HYBRID_MOE_OFFLOAD`** | `4,12 GiB` Metal + `46,4 GiB` RAM + **`0 GiB` SSD** | `~21–33 tok/s` | **Référence fluide 0-swap en Q4** (cohérent avec retours communautaires ~23–35 tok/s). |
| **Mac 32 Go ou 64 Go** | Flash `422B` (`85,4–220 GiB`) | **`INFEASIBLE`** | `> 2,2×` RAM utilisable | `0` | **Refusé** (Flash requiert `>= 128 Go` pour `IQ1_S`, `>= 256 Go` pour Q2/Q3, ou relais API). |

> **Recette `llama.cpp` recommandée pour chercheurs sur macOS 32 Go (build `>= b13465`, mode texte sans Vision) :**
> - *Zéro swap (rapide, expérimental 2-bit, GWAYA obligatoire) :*
>   `llama-server -m NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --n-gpu-layers 99 --cpu-moe --ctx-size 8192 --jinja --reasoning-budget-message low`
> - *Batch scientifique nocturne (lent, haute fidélité Q2/Q4 via NVMe `mmap`) :*
>   `llama-server -m NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf --mmap --no-mlock --n-gpu-layers 99 --cpu-moe --ctx-size 8192 --jinja`
>   *(Garder `temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort` dans `{low, high, max}`, et ne pas charger le projecteur Vision `3,11 GiB` sur 32 Go.)*

---

## 4. Mode « Recherche Scientifique Uniquement » & conformité licence Mistral 5

La **`Mistral 5 Ecosystem Open-Weight License`** (licence MIT modifiée) permet un déploiement gratuit — y compris sur les postes macOS 32 Go et RTX des chercheurs contributeurs — **à condition de respecter strictement deux frontières juridiques codées fail-closed dans `evaluate_mistral5_license_compliance()`** :

| Mode d'usage HiveMind | Clause licence Mistral 5 | Autorisé gratuitement ? | Conditions techniques obligatoires (fail-closed) |
|---|---|---|---|
| **Recherche interne & benchmarks** (`INTERNAL_RESEARCH_EVAL`) | §3(a) évaluation interne | **OUI** | Aucun accès tiers ; mesures internes (M5-0 / M5-1 / M5-2). |
| **Offre HiveMind *Recherche Scientifique Uniquement*** (`SCIENTIFIC_RESEARCH_LOCAL_HARNESS`) | §3(a) + §2(a) harnais embarqué non-MaaS | **OUI** | **1.** Exécution locale sur le Mac 32 Go+ / RTX du chercheur **OU** strictement embarquée dans le pipeline de vérification scientifique GWAYA (Lean 4, Quantum, Bio, Physique, CWE) ; **2.** `expose_raw_third_party_api = False` (zéro endpoint générique public `/v1/chat/completions`) ; **3.** Revenu annuel `<= 1 Md USD` ; **4.** Mention explicite de la licence Mistral 5 et des limites de quantification. |
| **Relais API d'escalade** (`API_RELAY_TO_HOSTED_PROVIDER`) | §2(b) simple relais & §3(b) | **OUI** | Appels relayés vers Mistral API (`mistral-5-nano` / `flash`) ou OpenRouter (`0 MiB` T4). |
| **Auto-hébergement MaaS public** (`THIRD_PARTY_SELF_HOSTED_MAAS` ou `expose_raw_third_party_api=True`) | §2(i) restriction Model-as-a-Service | **NON (BLOQUÉ)** | **Refusé fail-closed même sous étiquette « recherche »** (ex. interdit d'exposer des poids Mistral 5 auto-hébergés comme API brute tierce via `hivemind-openrouter` sans accord commercial Mistral). |

> **Point de vigilance honnête :** apposer la mention « recherche scientifique uniquement » ne suffit **pas** à rendre conforme une API publique générique auto-hébergée (§2i). La conformité réelle repose sur l'architecture **Local-First (le chercheur exécute les poids quantifiés sur son propre Mac 32 Go / RTX via HiveMind)** + **harnais scientifique embarqué GWAYA sans API tierce brute**.

---

## 5. Architecture d'intégration proposée dans HiveMind (sans casser la stabilité T4)

```text
Requête Scientifique (Lean 4 / Quantum / Bio / CWE)
  └─► Tier 1 — Compagnon Junior sur T4 (existant, prouvé MET/PASS #1262/#1265/#1269/#1270)
        • Générateur : qwen3.5:9b (6 293 MiB, 25 tok/s, num_predict=2048)
        • Porte déterministe : GWAYA v2 wrapper + GWAYA v3b + Judge A (CPU)
        • Juge : JEPA-X² DPO v4 (Quantum p080 / Bio p070)
            │
            ▼ (uniquement si escaladé : gwaya_rejected / judge_veto / hors domaine complexe)
  └─► Tier 2 — Enseignant Senior Open-Weight — Mode Recherche Scientifique Uniquement (Mistral 5)
        • Option 2A (RTX 2070/3060 + >= 64 Go RAM, 0 USD) : NemoChonk-Nano UD-Q4_K_XL (offload CPU MoE)
        • Option 2B (macOS Apple Silicon 32 Go, 0 USD, local chercheur) :
            - Rapide expérimental 0-swap : UD-IQ2_XXS (24,92 GiB) via llama.cpp --cpu-moe
            - Batch nocturne fidèle (lent) : UD-Q2_K_XL (35,69 GiB) ou UD-Q4_K_XL (49,71 GiB) via --mmap
        • Option 2C (0 MiB T4, relais API §2b) : Mistral API / OpenRouter (Nano ou Flash-422B)
        • VERROU OBLIGATOIRE : toute sortie Tier 2 repasse par la porte déterministe GWAYA / oracle
          (Lean 4, Verus, ASan, Qiskit/Stim, tests cachés) avant livraison ou collecte distillation.
```

### Synergie directe avec **Mistral Discovery** (lancé le 22 déc. 2026)
L'équipe **Mistral Discovery** (« *l'ambition des Bell Labs, l'ouverture du CERN* », partenaires CNRS, INRIA, CERN, ASML) construit un **dataset mathématique ouvert** et recrute en physique quantique, chimie computationnelle et matériaux :
1. **Contribution naturelle de SocrateAI / HiveMind :** nos pipelines de vérification formelle **Lean 4** (`Lean A MET` à `1,1 %` faux-positifs sur `miniF2F-test`, `HiveMindSpec.lean`, `JepaNestingSpec.lean`), nos bancs **Quantum** (`SocrateAI-Scientific-QuantumComputing`, Cat-Qubits/FPGA) et **Bio** fournissent des *verifiers* déterministes complémentaires — accessibles aux chercheurs académiques même sur un portable macOS 32 Go en mode batch local.
2. **Protocole strict sur les futurs datasets Mistral Discovery :** appliquer le filtre de décontamination n-grammes (`Jaccard < 0,70`) et l'audit de licence (`CC BY-NC` / sans licence écartés avant publication de poids).

---

## 6. Protocole d'évaluation pré-enregistrable (après stabilisation, zéro T4 requis)

Avant toute promotion dans HiveMind, exécuter cette évaluation en trois phases **hors T4** :

- **Phase M5-0 (RTX + 64 Go RAM ou relais API, `0 MiB` T4) :**
  1. Rejouer les **23 tâches quantiques escaladées** et **11 tâches bio escaladées** du jeu figé `E_JUNIOR_FIRST_TEST_REQUESTS_2026-12-23.json` (`sha256 628ed626…`) sur `NemoChonk-Nano-95B` (`reasoning_effort=high`) sous la **même porte GWAYA v2/v3b + tests cachés**.
  2. Mesurer le taux réel de résolution corrigée, le taux de faux-`VERIFIED` (garde-fou `<= 10 %`), la latence médiane et le débit réel (`tok/s`).
- **Phase M5-1 (Domaine Sécurité `CWE` / `jepa-seclm`) :**
  1. Évaluer `NemoChonk-Nano-95B` sur un split disjoint `CWE` / `ASan` pour vérifier si son score publié `CWE-Bench-AA 68,3` se traduit en correctifs validés par ASan/UBSan.
- **Phase M5-2 (Validation macOS Apple Silicon 32 Go — Recherche Scientifique Locale) :**
  1. Comparer sur un poste macOS 32 Go réel (M-Pro/Max) les 3 configurations : `UD-IQ2_XXS` (0-swap), `UD-Q2_K_XL` (`--mmap` SSD), et `UD-Q4_K_XL` (`--mmap` SSD) sur 12 tâches scientifiques escaladées sous GWAYA.
  2. Mesurer le **taux de rejet GWAYA lié à la quantification 2-bit** (`UD-IQ2_XXS` vs `UD-Q2_K_XL`/`UD-Q4_K_XL`), le débit réel (`tok/s`), le pic mémoire macOS (`vm_stat` / `Activity Monitor`) et les lectures SSD (`iostat`, Go lus par tâche) afin de fixer un seuil honnête entre 2-bit rapide et Q2/Q4 lent.
- **Critère de promotion (modeste, fixé d'avance) :**
  - Résoudre `>= 50 %` des tâches escaladées par le Junior avec faux-`VERIFIED <= 10 %` sous GWAYA, sans régression du Compagnon T4, et respect 100 % fail-closed du mode `SCIENTIFIC_RESEARCH_LOCAL_HARNESS` (aucun MaaS auto-hébergé sans accord commercial).

---

## 7. Ce qui n'est PAS revendiqué (transparence)
- Aucun poids Mistral 5 n'a été téléchargé ni exécuté dans cette PR (ni sur T4, ni sur macOS).
- Les débits `tok/s` (RAM unifiée, CPU offload, et streaming SSD `mmap`) sont des bornes analytiques bande passante, pas des mesures réelles ; les lectures aléatoires SSD par expert peuvent varier fortement selon le contrôleur NVMe et la localité des experts.
- Les scores Artificial Analysis / Cyber Index / Terminal-Bench-Science / Unsloth KLD sont cités des cartes modèles publiées et doivent être reproduits sous nos propres oracles décontaminés.
- Le registre `JEPA_X_SPECIALIST_REGISTRY` (`len == 11`) et le compagnon junior T4 (`qwen3.5:9b`) ne sont pas modifiés.
