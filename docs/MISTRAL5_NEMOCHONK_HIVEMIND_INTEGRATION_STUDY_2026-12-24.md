# Étude d'intégration — Mistral 5 (`NemoChonk`) & Mistral Discovery dans HiveMind (T4, RTX et Essaim)

> **Date :** 24 décembre 2026 · **Statut :** étude d'ingénierie et pré-analyse **100 % CPU** (`0 MiB` VRAM sur la Tesla T4, `0 USD` GCP, aucun run GPU lancé pendant la stabilisation).
> **Sources vérifiées :** cartes modèles, `params.json`, tailles exactes des blobs safetensors/GGUF et `LICENSE.md` récupérés sur Hugging Face (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `mistralai/NemoChonk-Flash-422B-A24B-Preview`, `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`), annonce **Mistral Discovery** (22 déc. 2026).
> **Code & reçu scellé associés :** `src/hivemind/jepa/mistral5_feasibility.py`, `scripts/audit_mistral5_hivemind_fit.py`, `artifacts/experiments/E_MISTRAL5_NEMOCHONK_CPU_FEASIBILITY_2026-12-24.json`.

---

## 1. Synthèse exécutive (verdict franc)

1. **Sur la GCP Tesla T4 (`socreateai-agora-hermes-node1`, 15 360 MiB VRAM, plancher `4 300 MiB` `AGENTS.md`, ~30 Go RAM, Turing SM 7.5) :**
   - **NON pour les poids locaux.** Ni `NemoChonk-Nano-95B` (`58,94 GiB` officiel / `49,71 GiB` `UD-Q4_K_XL`) ni `NemoChonk-Flash-422B` (`240,53 GiB`) ne tiennent en VRAM T4 (`10,36 GiB` utilisables) ni proprement dans les ~30 Go de RAM hôte en Q4. Même le GGUF 2-bit extrême (`UD-IQ2_XXS`, `24,92 GiB`) saturera la RAM hôte et dégrade la précision syntaxique/logique nécessaire au vérifieur GWAYA.
   - **Décision T4 :** conserver **`qwen3.5:9b`** (`6 293 MiB`, `25 tok/s`, `MET` à `7,5 %` faux-`VERIFIED`, `#1265`, Bio `PASS 26/40`, Quantum run 2 `PASS 14/40`, `#1270`) + juges **JEPA-X² DPO v4** comme **Compagnon Junior (Tier 1)**.
2. **Sur une station locale RTX 2070 (8 Go) ou RTX 3060 (12 Go) + `>= 64 GiB` de RAM système :**
   - **OUI pour `NemoChonk-Nano-95B-A7B` (`UD-Q4_K_XL`, `49,71 GiB`) en offload hybride MoE GPU+CPU (`llama.cpp`) comme Enseignant Senior open-weight asynchrone (Tier 2, 0 USD GCP) !**
   - Pourquoi ça passe là où un modèle dense 70B échoue : l'architecture hybride **GDP linear attention + seulement `8 / 72` couches d'attention sparse-MQA (`n_kv_heads = 1`, `head_dim = 256`)** produit un cache KV minuscule (`~64 MiB` à `8k` en FP16 + `~256 MiB` d'état GDP) et **n'active que `6,7B` paramètres par token** (`~3,5–4,5 Go` lus par token en Q4 → plafond analytique bande passante mémoire **`~6–10 tok/s` en DDR4** et **`~11–18 tok/s` en DDR5**, **à mesurer réellement**).
   - Avec seulement `32 GiB` de RAM : seul `UD-IQ2_XXS` (`24,92 GiB`) tient à l'étroit — **non recommandé** pour GWAYA sans benchmark dédié.
3. **Pour `NemoChonk-Flash-422B-A24B` (et `Nano-95B` sans 64 Go RAM) :**
   - **Relais API d'escalade (Tier 2 / Frontier)** : utiliser `Flash-422B` (ou `Nano-95B`) uniquement sur les tâches escaladées par le Compagnon Junior (`~35–65 %` des tâches), via Mistral API ou OpenRouter (`0 MiB` VRAM T4, zéro coût GPU idle, **explicitement autorisé** par la licence Mistral 5 §2(b) / §3(b)), toujours filtré par la porte déterministe GWAYA avant toute confiance ou distillation.
4. **Alerte Licence critique (`Mistral 5 Ecosystem Open-Weight License`) :**
   - **Autorisé gratuitement** : recherche interne, évaluation, fine-tuning (§3a), utilisation embarquée dans un harnais spécifique type GWAYA (§2a), et simple relais vers un fournisseur hébergé (§2b).
   - **INTERDIT sans accord commercial Mistral (§2i)** : auto-héberger les poids Mistral 5 sur les GPUs HiveMind / communautaires pour vendre ou exposer une API **Model-as-a-Service (MaaS)** brute à des tiers (ex. exposer des poids auto-hébergés dans `hivemind-openrouter`). Ce garde-fou est codé fail-closed dans `evaluate_mistral5_license_compliance()`.

---

## 2. Spécifications techniques vérifiées (HF `params.json` & blobs, 24 déc. 2026)

| Caractéristique | `NemoChonk-Nano-95B-A7B-Preview` | `NemoChonk-Flash-422B-A24B-Preview` | Impact HiveMind |
|---|---|---|---|
| **Paramètres totaux / actifs** | **`95,2B` / `6,7B`** | **`422,1B` / `24,1B`** | Seuls `6,7B` actifs sur Nano → offload CPU RAM envisageable ! |
| **Couches & pattern hybride** | `72` couches : **`8` sparse-MQA (`*`)** + GDP linear (`M`) + MoE (`E`) | `92` couches : **`12` sparse-MQA (`*`)** + GDP linear + MoE | Cache KV minuscule (`n_kv_heads = 1`, `head_dim = 256`) |
| **Experts MoE** | `512` routés MXFP4 (**top-10**) + `1` partagé (`latent=768`) | `512` routés MXFP4 (**top-10**) + `1` partagé (`latent=1536`) | Granularité fine adaptée à l'offload sélectif / futur essaim |
| **Cache KV à `8 192` tokens** | **`64 MiB` (FP16) / `32 MiB` (FP8)** + `~256 MiB` état GDP | **`96 MiB` (FP16) / `48 MiB` (FP8)** + `~512 MiB` état GDP | Résout le goulot KV long contexte (`1M` max) |
| **Multimodalité & MTP** | Vision 30 couches (`1540×1540`, `mmproj 3,11 GiB`) + **MTP 3 tokens** | Vision 30 couches (`1540×1540`) + **MTP 3 tokens** | Compatible Vision-MoE (La Ruche, figures scientifiques, PDFs) |
| **Effort de raisonnement** | `low` / `high` (défaut) / `max` | `low` / `high` (défaut) / `max` | Couplage naturel avec la cascade d'escalade GWAYA |
| **Taille officielle safetensors** | **`58,94 GiB`** (4 shards, MXFP4+BF16) | **`240,53 GiB`** (13 shards, MXFP4+BF16) | Requis full-GPU : `1×H100/H200` (Nano) ; `8×H100` / `2×B200` (Flash) |
| **GGUF mesurés (`unsloth`)** | `UD-Q4_K_XL` **`49,71 GiB`**, `UD-Q3_K_XL` `46,48 GiB`, `UD-IQ2_XXS` `24,92 GiB` | ~`220 GiB` (est. Q4) / ~`110–130 GiB` (2-bit) | `UD-Q4_K_XL` Nano = cible réaliste sur station `>= 64 GiB` RAM |
| **Benchmarks publiés (non re-mesurés ici)** | Intelligence `35,6`, **Cyber `64,4` (CWE-Bench `#1` : `68,3`)**, **Terminal-Bench-Science `18,1`**, CritPt Hard `40,0` | Intelligence `40,4`, **Coding Agent `43,1`**, **Cyber `65,0`**, **Terminal-Bench-Science `22,9`**, **CritPt Hard `53,5`** | Très forte complémentarité sur **Sécurité (CWE)** et **Science** où les petits modèles plafonnent |

*(Note méthodologique : tous les scores de benchmarks ci-dessus sont cités des cartes modèles officielles Mistral / Artificial Analysis et ne sont **pas** encore reproduits dans le harnais HiveMind.)*

---

## 3. Matrice de faisabilité matérielle (calculée sur CPU par `mistral5_feasibility.py`)

Plafonds `tok/s` indiqués ci-dessous = **bornes analytiques bande-passante mémoire (non mesurées)** ; toute promotion exige une mesure réelle.

| Profil matériel HiveMind | Modèle / Quant | Verdict | VRAM GPU requise / dispo | RAM CPU requise / dispo | Débit théorique (non mesuré) | Recommandation |
|---|---|---|---|---|---|---|
| **GCP Spot T4** (`15,36 Go`, plancher `4,3 Go`, `30 Go` RAM) | Nano `UD-Q4_K_XL` (`49,7 GiB`) | **`INFEASIBLE`** | `4 220 / 11 060 MiB` | **`45,9 / 24,0 GiB`** | `0` | **Refusé.** Garder `qwen3.5:9b` sur T4. |
| **GCP Spot T4** | Nano `UD-IQ2_XXS` (`24,9 GiB`) | **`MARGINAL_LOW_BIT_NOT_RECOMMENDED`** | `4 220 / 11 060 MiB` | `21,1 / 24,0 GiB` | `~6–10 tok/s` | **Déconseillé** (risque OOM + dégradation 2-bit sur GWAYA). |
| **RTX 2070 (8 Go) + 32 GiB DDR4** | Nano `UD-Q4_K_XL` (`49,7 GiB`) | **`INFEASIBLE`** | `4 220 / 7 168 MiB` | **`45,9 / 26,0 GiB`** | `0` | RAM insuffisante pour Q4 (passer à 64 GiB RAM). |
| **RTX 2070 (8 Go) + 64 GiB DDR4** | Nano `UD-Q4_K_XL` (`49,7 GiB`) | **`FIT_HYBRID_MOE_OFFLOAD`** | **`4 220 / 7 168 MiB`** | **`45,9 / 56,0 GiB`** | `~7–11 tok/s` | **Viable en Enseignant Senior asynchrone local (`0 USD` GCP).** |
| **RTX 3060 (12 Go) + 64 GiB DDR5** | Nano `UD-Q4_K_XL` (`49,7 GiB`) | **`FIT_HYBRID_MOE_OFFLOAD`** | **`4 220 / 10 752 MiB`** | **`45,9 / 56,0 GiB`** | `~11–18 tok/s` | **Cible locale optimale (coût/latence/qualité).** |
| **Volontaire RTX 5090 (32 Go) + 128 GiB DDR5** | Nano `UD-Q4_K_XL` (`49,7 GiB`) | **`FIT_HYBRID_MOE_OFFLOAD`** | `4 188 / 30 720 MiB` | `45,9 / 116,0 GiB` | `~13–21 tok/s` | **Nœud communautaire Senior haute vitesse (FP4 natif Blackwell).** |
| **Tous les profils ci-dessus** | Flash `422B` Q4 (~`220 GiB`) | **`INFEASIBLE`** | `10 108 MiB` | **`210,7 GiB`** | `0` | **API d'escalade uniquement** (ou serveur `>= 256 GiB` RAM / multi-GPU). |

---

## 4. Architecture d'intégration proposée dans HiveMind (sans casser la stabilité T4)

```text
Requête Hermes / Scientifique
  └─► Tier 1 — Compagnon Junior sur T4 (existant, prouvé MET/PASS #1262/#1265/#1269/#1270)
        • Générateur : qwen3.5:9b (6 293 MiB, 25 tok/s, num_predict=2048)
        • Porte déterministe : GWAYA v2 wrapper + GWAYA v3b + Judge A (CPU)
        • Juge : JEPA-X² DPO v4 (Quantum p080 / Bio p070, après relèvement plafond ~1024 tok)
        • Traite ~35–65 % des tâches simples localement (0 coût API)
            │
            ▼ (uniquement si escaladé : gwaya_rejected / judge_veto / hors domaine complexe)
  └─► Tier 2 — Enseignant Senior Open-Weight (NOUVEAU — Mistral 5 NemoChonk)
        • Option 2A (0 USD GCP, asynchrone) : NemoChonk-Nano-95B UD-Q4_K_XL sur station RTX 2070/3060 + 64 GiB RAM
          (`llama-server --n-gpu-layers 99 -ot ".ffn_.*_exps.=CPU" --ctx-size 16384`)
        • Option 2B (0 MiB T4, pay-per-token) : Relais API vers NemoChonk-Flash-422B / Nano-95B
          (reasoning_effort="low" par défaut, "max" uniquement si 1er essai rejeté par GWAYA)
        • OBLIGATOIRE : toute sortie Tier 2 repasse par la porte déterministe GWAYA / oracle (Lean 4, Verus, ASan,
          Qiskit/Stim, tests cachés) avant livraison ou collecte pour distillation future.
```

### Synergie directe avec **Mistral Discovery** (lancé le 22 déc. 2026)
L'équipe **Mistral Discovery** (« *l'ambition des Bell Labs, l'ouverture du CERN* », partenaires CNRS, INRIA, CERN, ASML) construit un **dataset mathématique ouvert** et recrute en physique quantique, chimie computationnelle et matériaux :
1. **Contribution naturelle de SocrateAI / HiveMind :** nos pipelines de vérification formelle **Lean 4** (`Lean A MET` à `1,1 %` faux-positifs sur `miniF2F-test`, `HiveMindSpec.lean`, `JepaNestingSpec.lean`), nos bancs **Quantum** (`SocrateAI-Scientific-QuantumComputing`, Cat-Qubits/FPGA) et **Bio** fournissent exactement le type de *verifiers* déterministes complémentaires aux modèles ouverts de Mistral Discovery.
2. **Protocole strict sur les futurs datasets Mistral Discovery :** avant tout entraînement HiveMind sur un dataset Mistral Discovery, appliquer le filtre de décontamination n-grammes (`Jaccard < 0,70`) et l'audit de licence (`CC BY-NC` / sans licence écartés avant publication de poids).

---

## 5. Protocole d'évaluation pré-enregistrable (après stabilisation, zéro T4 requis)

Avant toute adoption en production dans HiveMind, exécuter cette évaluation en deux phases **hors T4** :

- **Phase M5-0 (Station locale RTX + 64 Go RAM ou relais API, `0 MiB` T4) :**
  1. Rejouer les **23 tâches quantiques escaladées** et **11 tâches bio escaladées** du jeu figé `E_JUNIOR_FIRST_TEST_REQUESTS_2026-12-23.json` (`sha256 628ed626…`) sur `NemoChonk-Nano-95B` (`reasoning_effort=high`) sous la **même porte GWAYA v2/v3b + tests cachés**.
  2. Mesurer le taux réel de résolution corrigée sur les tâches escaladées, le taux de faux-`VERIFIED` (garde-fou `<= 10 %`), la latence médiane réelle (`s/requête`) et le débit réel (`tok/s`).
- **Phase M5-1 (Domaine Sécurité `CWE` / `jepa-seclm`) :**
  1. Évaluer `NemoChonk-Nano-95B` sur un split disjoint `CWE` / `ASan` (sans toucher aux splits déjà dépensés) pour tester si son score publié `CWE-Bench-AA 68,3` se traduit en correctifs vérifiés par oracle ASan/UBSan.
- **Critère de promotion (modeste, fixé d'avance) :**
  - Résoudre `>= 50 %` des tâches escaladées par le Junior avec faux-`VERIFIED <= 10 %` sous GWAYA, à coût/latence compatible avec le flux asynchrone, et respect 100 % fail-closed de la licence Mistral 5 (aucun MaaS auto-hébergé sans accord commercial).

---

## 6. Ce qui n'est PAS revendiqué (transparence)
- Aucun poids Mistral 5 n'a été téléchargé ni exécuté dans cette PR.
- Les débits `tok/s` sont des bornes analytiques issues de la bande passante mémoire, pas des mesures réelles.
- Les scores Artificial Analysis / Cyber Index / Terminal-Bench-Science sont cités des cartes modèles officielles et doivent être reproduits sous nos propres oracles décontaminés.
- Le registre `JEPA_X_SPECIALIST_REGISTRY` (`len == 11`) et le compagnon junior T4 (`qwen3.5:9b`) ne sont pas modifiés.
