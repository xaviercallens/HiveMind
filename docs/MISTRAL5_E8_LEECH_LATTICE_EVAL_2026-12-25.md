# Évaluation — Quantification $E_8$ vs Leech ($\Lambda_{24}$) & codecs de treillis universels pour `NemoChonk-Nano` / `Nano-Light` dans HiveMind

> **Date :** 25 décembre 2026 · **Statut :** évaluation analytique **100 % CPU** (`0 MiB` VRAM T4, zéro entraînement lancé).
> **Code & reçu scellé :** `src/hivemind/jepa/mistral5_lattice_compression.py`, `artifacts/experiments/E_MISTRAL5_E8_LEECH_LATTICE_EVAL_2026-12-25.json`.
> **Modules HiveMind audités :** `hivemind.compress.lattice_quantizer` (décodeurs Conway-Sloane / Zenodo `10.5281/zenodo.23295142`, `0` erreur sur `3e6` tests exhaustifs), `hivemind.compress.kv_lattice`, `hivemind.compress.certified_lattice_bridge`, `hivemind.compress.niemeier_zeta_certifier`, `hivemind.jepa.nullspace_e8_codec`.

---

## 1. Verdict franc (sans surenchère)

1. **Oui, la pile de treillis universels ($E_8$ + rotation d'incohérence KLT/Hadamard) aide fortement — surtout sur la QUALITÉ à 2 bits (où le GGUF scalaire `IQ2_XXS` s'effondre) et combinée à un élagage d'experts MoE (« `NemoChonk-Nano-Light` »).**
2. **Non, un treillis ($E_8$ ou Leech) seul ne suffit PAS à faire tenir `NemoChonk-Nano-95B` complet (`95,2B` / `89,5B` texte) dans les `10,80 GiB` utilisables de la Tesla T4** (en respectant le plancher `4 300 MiB` `AGENTS.md`). Il faut **les deux leviers combinés** : *rotation d'incohérence KLT/Hadamard + $E_8$* **+** *élagage d'experts MoE scientifiques* (puisque `~91,7 %` des poids sont dans les 512 experts routés, avec déjà `1,27M` colonnes `w2` exactement nulles relevées sur HF).
3. **$E_8$ bat Leech ($\Lambda_{24}$) en priorité d'ingénierie pour HiveMind aujourd'hui :**
   - **$E_8$** capture déjà **~64 % du gain total de Leech** (`+0,654 dB` vs `+1,028 dB` par rapport au scalaire $\mathbb{Z}$), son décodeur exact Conway-Sloane (`0` erreur sur `3e6` requêtes) est **déjà dans HiveMind**, il divise **toutes** les dimensions de NemoChonk (`head_dim = 256` = `32` blocs $E_8$, `latent = 768` = `96` blocs $E_8$), et un codebook $E_8$ 2 bits ($2^{16}$ entrées) tient en **SRAM/L1 GPU**.
   - **Leech ($\Lambda_{24}$)** n'apporte que **`+0,374 dB` (`0,062 bit/dim`) supplémentaires** au-dessus de $E_8$ à haut débit, ne divise pas `head_dim = 256` (reste 16 → inadapté au cache KV), et **n'a pas encore de décodeur Golay $G_{24}$ rapide ni de kernel GPU** dans HiveMind (seule la certification thêta/Epstein-zêta existe aujourd'hui). Son créneau réel est le régime extrême **`1,0–1,5 bit/poids`** (196 560 vecteurs minimaux vs 240 pour $E_8$) pour l'archivage d'experts froids ou le cas extrême T4 après validation de $E_8$.

---

## 2. Comparatif mathématique exact : $\mathbb{Z}$ vs $A_2$ vs $E_8$ vs Leech ($\Lambda_{24}$)

| Treillis | Dim | NSM $G(\Lambda)$ | Réduction MSE vs $\mathbb{Z}$ | Gain SNR (dB) | Gain débit Zador (b/dim) | Kissing | Décodeur dans HiveMind ? | Kernel GPU fusionné ? | Rôle optimal NemoChonk |
|---|---|---|---|---|---|---|---|---|---|
| **$\mathbb{Z}$** (scalaire) | 1 | `0,083333` | `0,000 %` | `+0,000 dB` | `0,0000` | 2 | Oui | Oui (`llama.cpp`) | Baseline GGUF classique |
| **$A_2$** (hexagonal) | 2 | `0,080188` | `-3,775 %` | `+0,167 dB` | `0,0278` | 6 | **Oui** (`kv_lattice.py`) | Non (PyTorch E11) | **Cache KV 2D RoPE sans transformée** (H1.6) |
| **$E_8$** (Gosset) | 8 | `0,071682` | **`-13,981 %`** | **`+0,654 dB`** | `0,1086` | 240 | **Oui** (`lattice_quantizer.py`) | **À écrire** (LUT $2^{16}$) | **Poids MoE 2,0–3,0 bpw (+ KLT/Hadamard) & KV E11** |
| **Leech ($\Lambda_{24}$)** | 24 | `0,065771` *(Tier L)* | **`-21,075 %`** | **`+1,028 dB`** | `0,1707` | 196 560 | **Non** *(zêta certifié seul)* | **À écrire** (Golay $G_{24}$) | **Phase 2 : experts froids `1,0–1,5 bpw` uniquement** |

> **Nuance cruciale bas débit (`1,5–2,0 bpw`) :** les `0,109 bpd` ($E_8$) / `0,171 bpd` (Leech) ci-dessus sont les bornes asymptotiques **haut débit** de Zador. À **`2,0 bpw`**, lorsque l'on combine **rotation d'incohérence KLT/Hadamard (`H1.5` / `H1.10`)** + **quantification sphérique sur coquilles $E_8$ (style QuIP# E8P)**, le gain pratique contre un 2-bit scalaire naïf (qui s'effondre sur les *outliers* de poids) est nettement supérieur — **mais reste une hypothèse à mesurer sur NemoChonk-Nano sous GWAYA** avant toute revendication.

---

## 3. Est-ce que `NemoChonk-Nano` ou `Nano-Light` tient dans HiveMind ? (calcul exact)

Base vérifiée texte seul (sans projecteur Vision `3,11 GiB` ni tête MTP `3,53 GiB`) : **`4,5B` denses/attention/embeddings (`3,6–4,1 GiB` conservés en Q6/Q8 pour ne pas casser le raisonnement) + `85,0B` experts MoE routés (`512` experts, top-10 actifs)**, incluant `+3,5 %` d'overhead d'échelles de bloc + `0,31 GiB` KV/GDP (`8k`) + `0,50 GiB` runtime.

| Variante `NemoChonk` | Experts gardés | Paramètres texte | Treillis & débit routé | Empreinte totale | T4 VRAM (`10,80 GiB` utiles) | RTX 2070 (8 Go) + 32 Go RAM | Mac 32 Go Metal défaut (`20,33 GiB`) | GPU 24 Go (3090/4090) | RTX 5090 (32 Go) |
|---|---|---|---|---|---|---|---|---|---|
| **`nano-full-e8-2.0bpw`** | `512/512` (100 %) | `89,5B` | **$E_8$ `2,0 bpw`** | **`25,40 GiB`** | Non *(hybride RAM serré)* | **OUI (0 swap)** | Non *(OUI avec `sysctl` ou split CPU)* | Non | **OUI (100 % VRAM)** |
| **`nano-full-leech-1.5bpw`** | `512/512` (100 %) | `89,5B` | **Leech `1,5 bpw`** | **`20,27 GiB`** | Non | **OUI (0 swap)** | **OUI (sans `sysctl` !)** | **OUI (100 % VRAM)** | **OUI (100 % VRAM)** |
| **`nano-light-50pct-e8-3.0bpw`** | `256/512` (50 % sci) | `47,0B` | **$E_8$ `3,0 bpw`** | **`20,27 GiB`** | Non | **OUI (0 swap)** | **OUI (sans `sysctl` !)** | **OUI (100 % VRAM)** | **OUI (100 % VRAM)** |
| **`nano-light-50pct-e8-2.0bpw`** | `256/512` (50 % sci) | `47,0B` | **$E_8$ `2,0 bpw`** | **`15,15 GiB`** | Non *(OUI hybride T4 `4,4+10,2`)* | **OUI (0 swap)** | **OUI (~11 Go libres OS !)** | **OUI (100 % VRAM)** | **OUI (100 % VRAM)** |
| **`nano-light-31pct-e8-2.0bpw`** | `160/512` (31 % sci) | `31,1B` | **$E_8$ `2,0 bpw`** | **`10,81 GiB`** | Limite (`+0,01 GiB`) | **OUI (0 swap)** | **OUI** | **OUI** | **OUI** |
| **`nano-light-31pct-leech-1.5bpw`** | `160/512` (31 % sci) | `31,1B` | **Leech `1,5 bpw`** | **`9,21 GiB`** | **OUI (`5,9 Go` libres > `4,3 Go` !)** | **OUI (0 swap)** | **OUI** | **OUI** | **OUI** |

### Ce que ce tableau révèle d'essentiel
- **Sans élagage MoE (`512/512`) :**
  - **KLT/Hadamard + $E_8$ (`2,0 bpw`, `25,40 GiB`)** débloque immédiatement **RTX 2070 + 32 Go RAM (sans achat de RAM !)**, **RTX 5090 (100 % VRAM)** et **Mac 32 Go sans swap SSD**, avec une qualité attendue très supérieure au 2-bit scalaire `UD-IQ2_XXS`.
  - **Leech (`1,5 bpw`, `20,27 GiB`)** fait passer le modèle **complet** sous le plafond Metal par défaut du Mac 32 Go (`20,33 GiB`) et sur **un seul GPU 24 Go (RTX 3090/4090)**.
- **Avec élagage d'experts scientifiques (`Nano-Light-50%` = `256/512` experts, encore `6,7B` actifs par token !):**
  - **`Nano-Light-50%` + $E_8$ `3,0 bpw` (`20,27 GiB`)** ou **`2,0 bpw` (`15,15 GiB`)** devient le **véritable point optimal HiveMind** : qualité quasi sans perte (`3,0 bpw` $E_8$) tenant **100 % dans un Mac 32 Go sans `sysctl`**, dans un **GPU 24 Go**, ou dans ta **RTX 2070 + 32 Go RAM actuelle** (mode *Recherche Scientifique Uniquement*, licence Mistral 5 autorisant les dérivés hors MaaS §2i).
- **Pour la Tesla T4 (`10,80 GiB` utiles) :** faire tenir `Nano-Light-31%` en VRAM T4 exige à la fois un élagage agressif (`69 %` des experts retirés) et un kernel Leech `1,5 bpw` inédit — **risque élevé**. Sur T4, **`qwen3.5:9b` (`6,29 GiB`, `MET` 7,5 %) + JEPA-X² DPO v4** reste la base la plus sûre, tandis que `Nano-Light-50%` en $E_8$ tourne en Tier 2 sur Mac 32 Go / RTX 2070+32 Go / RTX 5090.

---

## 4. Acquis actuels vs verrous techniques à lever

### Déjà acquis dans la pile treillis HiveMind
1. **Décodeurs exacts $E_8$ / $A_2$ / $D_n$** (`lattice_quantizer.py` & `kv_lattice.py`, `0` erreur sur `3e6` tests exhaustifs, Zenodo `10.5281/zenodo.23295142`).
2. **Comptabilité de débit factorisée honnête**, garantissant des comparaisons à octets égaux ($E_8$ vs $\mathbb{Z}^8$).
3. **Pipeline de décorrélation / incohérence (`H1.5` / `H1.10` KLT + $E_8$, `H1.6` $A_2$ sur plans RoPE 2D)** — indispensable pour rendre les poids MoE isotropes avant projection sur $E_8$.
4. **Certification formelle (Lean 4 `FrustrationDominanceAndPruningCert.lean`, `certified_lattice_bridge.py`, `niemeier_zeta_certifier.py`).**

### Verrous techniques restants (honnêteté)
1. **Kernel d'inférence fusionné $E_8$ (`E8P` LUT $2^{16}$ en CUDA / Metal / `llama.cpp`) :** aujourd'hui `lattice_quantizer.py` tourne en float64 NumPy/PyTorch pour la calibration et la compression hors-ligne, pas pour le décodage token-par-token rapide.
2. **Décodeur rapide Leech $\Lambda_{24}$ (Golay $G_{24}$ / Turyn $3\times E_8$) :** non encore implémenté dans HiveMind (seule la certification de la fonction zêta d'Epstein existe).
3. **Calibration empirique de l'élagage MoE sur `NemoChonk-Nano` :** mesurer la perte réelle de `256/512` experts sur les tâches scientifiques GWAYA (Lean 4, Quantum, Bio, CWE) vs modèle complet.

---

## 5. Feuille de route pré-enregistrable recommandée (3 étapes, priorité $E_8$)

1. **Étape `M5-L0` (Calibration sur 1 couche MoE réelle, hors T4 ou Spot éphémère) :** appliquer rotation Hadamard/KLT + `nearest_e8` (`2,0 bpw` et `3,0 bpw`) sur un bloc MoE réel de `NemoChonk-Nano` et vérifier que `relMSE(E8) / relMSE(Z8) < 0,86` (et KLD < `UD-IQ2_XXS`).
2. **Étape `M5-L1` (Élagage scientifique `Nano-Light-50%` = `256/512` experts) :** collecter les fréquences de routage des 512 experts sur le banc scientifique HiveMind (Lean 4 / Quantum / Bio / CWE), supprimer les 50 % d'experts dormants (en commençant par les `1,27M` colonnes `w2` nulles), et vérifier `<= 10 %` faux-`VERIFIED` sous GWAYA.
3. **Étape `M5-L2` (Kernel CUDA/Metal $E_8$ 2 bits, puis seulement Leech `1,5 bpw` si nécessaire) :** porter un kernel LUT $E_8$ dans `llama.cpp` / backend d'inférence avant d'envisager un décodeur Golay $G_{24}$ pour Leech.
