<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# Audit des versions GWAYA (v3.4 -> v3.13.1 / "GwenLaya v4") : Poids vs Post-Processing (2026-12-17)

> **Question posee :** faut-il migrer vers une version plus recente de GWAYA (`v4`, `v3.8`, `v3.5`), ou le gain d'un changement de modele / entrainement est-il minime face au post-processing (porte deterministe + boucle de verification/reparation) ?
> **Verdict court :** **votre intuition est confirmee par vos propres chiffres audites.** Le vrai levier vient du **post-processing deterministe** (execution d'oracles, nombre de tests visibles, porte math PoT, porte Lean 4 durcie, routage propre), **pas** d'un nouveau modele neural ni d'une cascade aveugle.

## 1. Clarification des versions & etat de HiveMind
- Il n'existe **pas** de release separee `v4.0.0` dans `xaviercallens/GWAYA-GwenLayaOpenModel`. **« GwenLaya v4 »** designe le papier et l'architecture (`papers/gwenlaya_v4.pdf`) introduits en `v3.2.0`–`v3.4.0` puis iteres jusqu'a la derniere release **`v3.13.1`** (`2026-10-17`, derniers commits routage `2026-10-25`, `d349635`).
- Le fichier vendore dans HiveMind (`third_party/gwaya/ast_audit.py`) est **deja identique bit-a-bit** a l'upstream `v3.13.1` (`sha256 = af8f382c5a670bfc2e3632bf91d942d78810c54bc3f8f7014162ebf22b37dd7b`). Aucune mise a jour de `ast_audit.py` n'est necessaire.
- **Note Zenodo :** le depot Zenodo de la revision `3.13.0` de GWAYA reste un **brouillon en attente de publication explicite** (dernier record publie : `v3.10.0`, DOI `10.5281/zenodo.23300156`, Concept DOI `10.5281/zenodo.23121787`).

## 2. Preuve interne HiveMind : Post-processing vs Entrainement RFT (E15 & E16)
Source : `artifacts/experiments/E15_gwaya_rft_report.json` (`Qwen2.5-Coder-1.5B`, MBPP-sanitized `n=257`, HumanEval `n=164`, `controls_all_passed=true`) et `artifacts/experiments/E16_gwaya_lite_t4_report.json` (`Q4_K_M` sur Tesla T4, `n=257`).

| Comparaison | Mesure | Ecart | Paires discordantes | p-value (McNemar) | Lecture honnete |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **E15 `C1 - C0`** *(boucle porte GWAYA seule, 0 entrainement)* | `65.76% -> 72.76%` | **`+7.00 pt`** | `19 / 1` | **`4.01e-5`** | **Gain massif et reel** (203 gagnants par candidats, 1 par `repair1`) |
| **E15 `C2 - C0`** *(RFT seul, sans boucle porte)* | `65.76% -> 66.54%` | `+0.78 pt` | `15 / 13` | `0.851` | **Bruit statistique** (mais `-25%` tokens : `19 285 -> 14 391`) |
| **E15 `C2h - C0h`** *(RFT seul sur HumanEval)* | `67.07% -> 67.68%` | `+0.61 pt` | `12 / 11` | `1.000` | **Bruit statistique** |
| **E15 `C3 - C1`** *(RFT ajoute sur la boucle porte)* | `72.76% -> 73.93%` | `+1.17 pt` | `12 / 9` | `0.664` | **Non significatif en precision** (mais `-31%` temps GPU : `1001s -> 689s`) |
| **E16 1.5B `L - R`** *(boucle GWAYA-Lite Q4_K_M)* | `64.59% -> 73.15%` | **`+8.56 pt`** | **`22 / 0`** | **`4.77e-7`** | **Zero regression**, precision porte `92.61%` |
| **E16 3B `L - R`** *(boucle GWAYA-Lite Q4_K_M)* | `72.76% -> 80.16%` | **`+7.39 pt`** | **`19 / 0`** | **`3.81e-6`** | **Zero regression**, precision porte `92.79%` |
| **E16 7B `L - R`** *(boucle GWAYA-Lite Q4_K_M)* | `81.71% -> 85.60%` | **`+3.89 pt`** | **`10 / 0`** | **`1.95e-3`** | **Zero regression**, precision porte `94.83%` |

## 3. Synthese des releases GWAYA v3.5 -> v3.13.1 (ce qui a marche vs echoue)
Toutes les valeurs ci-dessous proviennent des notes de release auditees et de `docs/NEXT_STEPS_PHASE4.md` de `GWAYA-GwenLayaOpenModel`.

### Ce qui a apporte un vrai gain (post-processing / preuve deterministe)
- **`v3.5.0` — Porte Math Program-of-Thought (`gwaya/math_pot_runtime.py`) :** taux de faux positifs confiants sur math (4B) reduit de **`38.8% -> 2.6%`** (`94%` de precision a `45%` de couverture). Sur `v3.10.0` (jeu frais F, 9B) : **`0.4%`** avec porte vs `7.8%` par log-prob.
- **`v3.7–v3.8.0` — Profondeur de tests visibles (Rust) :** taux de faux positifs confiants (9B) passe de **`6.1% -> 3.2% -> 1.4%`** pour `1 / 2 / 3` tests visibles.
- **`v3.9.0` — Profondeur de tests visibles (Python, A17) :** faux positifs confiants reduits de **`13.9% -> 3.6%` (4B)** et **`14.7% -> 4.6%` (9B)** en passant de `1` a `8` tests visibles (avec baisse de couverture `81.5% -> 71.2%` pour 4B).
- **`v3.9.0–v3.10.0` — Porte Lean 4 durcie (`gwaya/lean_gate.py`) :** second processus Lean de confiance + correspondance de type exacte/definitionnelle + `collectAxioms` (bloque `sorryAx` et les substitutions d'enonce). `v3.10.0` prouve `69/223` miniF2F-test et `76/229` F-valid en 9B greedy.
- **`2026-10-25` (PRs `#24–#31`) — Durcissement du routage :** retirer le mot-cle Python `'class '` supprime **`38/39`** faux routages sur GSM8K ; mots-cles entiers + abstention.

### Ce qui a donne un gain nul ou negatif (modeles / selecteurs neuraux)
- **`v3.6–v3.10.0` — Laya v1 (ModernBERT-large LoRA) :** bat le log-prob brut (`H1`, AURC `-0.104 [-0.132, -0.078]`, porte par les maths seules), mais **ne bat PAS la porte executee (`H3`, `-0.002 [-0.022, +0.016]`)**, et **fait legerement moins bien qu'une simple regression logistique sur les memes features** (AUROC `-0.004 [-0.015, +0.006]`, AURC `+0.010 [+0.003, +0.019]`). Sur Rust frais (69 taches), Laya est sous la regression.
- **`v3.10.0` — Cascade aveugle `2B -> 4B -> 9B` :** cout **`1.74x`**, precision **`-0.007 [-0.026, +0.012]`** (aucune economie).
- **`v3.12.0` — Laya v2 (A28), best-of-8 (A29/A30), selecteur appris (A32) :** tous **resultats nuls**.
- **`v3.13.0` — Verifier V2 (tests auto-generes par le meme modele, A33) :** **pas un levier**.
- **`v3.13.0` — Montee `Qwen3.5` `9B -> 27B` sur jeu scelle G (218 taches Python fraiches) :** **pas un levier** sur la lecture certifiee (aucun seuil ne certifie `risk <= 0.10` a `delta = 0.10` ; top 40 % a ~`0.88` de precision vs `0.64` sans filtre). `35B-A3B` AWQ a echoue 2 fois au chargement.
- **`2026-10-25` (PR `#31`) — Routage par embeddings (`bge-small`, `k=15`) :** echoue hors domaine (`83%` de faux routages GSM8K, `29%` Rust).
- **Attention quantification `Qwen3.5-4B/9B` :** tous les scores `v3.5–v3.13` sont en **`bf16` sur TPU v5e**. Le mode **`Q4_K_M` sur Ollama/T4 n'a jamais ete calibre ni valide de bout en bout**.

## 4. Decision recommandee : Garder / Porter / Ignorer

| Categorie | Elements | Pourquoi |
| :--- | :--- | :--- |
| **GARDER** | `GWAYA-Lite` (`Qwen2.5-Coder 1.5B/3B/7B Q4_K_M`), `third_party/gwaya/ast_audit.py` (deja identique a `v3.13.1`), selection directe mono-palier sans cascade aveugle | Calibre sur Tesla T4, `0` regression sur E16, deja integre |
| **PORTER (fort ROI, `0 $` GPU)** | 1) Porte Math PoT (`v3.5`, `math_pot_runtime.py`)<br>2) Porte Lean 4 durcie (`v3.9`, `lean_gate.py`)<br>3) Plus d'assertions visibles / tests ecrits par un **autre** modele ou property-based (`A17` / Phase 4)<br>4) Isolation `bwrap` (`gwaya/sandbox.py`)<br>5) Regles anti-confuseurs mots-cles entiers + abstention (`2026-10-25`) | Ce sont les seuls leviers ayant prouve une forte baisse des faux positifs confiants |
| **IGNORER / NE PAS MIGRER** | `Laya v1/v2` (ModernBERT LoRA), cascade aveugle `2B->4B->9B`, `V2` auto-tests meme modele, `Qwen3.5-27B/35B-A3B`, routage `bge-small`, migration par defaut vers `Qwen3.5 Q4_K_M` non calibre | Resultats nuls, surcout (`1.74x`), ou non valides sur Tesla T4 `Q4_K_M` |
