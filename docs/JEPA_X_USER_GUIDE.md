# Guide Utilisateur JEPA-X v2 — Comprendre, Utiliser et Déployer l'Essaim Spécialisé HiveMind

**Version :** `JEPA-X v2.0.0` (5 décembre 2026)  
**Archive Zenodo :** [`10.5281/zenodo.24868986`](https://doi.org/10.5281/zenodo.24868986) (Concept DOI : `10.5281/zenodo.24794365`)  
**Dépôts Hugging Face :** `14` dépôts publics vérifiés sous [`huggingface.co/callensxavier`](https://huggingface.co/callensxavier)  
**Feuille de route liée :** [`ROADMAP.md` §3.25 (Season 36)](../ROADMAP.md) · [`JEPA_X_MULTI_DOMAIN_ROADMAP_2026.md`](roadmap/JEPA_X_MULTI_DOMAIN_ROADMAP_2026.md) · **Plan 10→1 000 GPU & Proposition LeCun (`EN/FR`) :** [`JEPAXatacaleplan.md`](../JEPAXatacaleplan.md)

> [!NOTE]
> **Confidentialité — Distinguer exécution locale vs passerelle publique (PoC) :**
> - **Chez vous / en entreprise sur machine interne** (`127.0.0.1:11434` Ollama ou `127.0.0.1:8094` `jepa_leanlm_server.py`) : aucune donnée ne quitte votre serveur local.
> - **Sur la passerelle publique communautaire HiveMind (`Proof of concept`)** : envoyez uniquement des données publiques et non sensibles, car les requêtes publiques peuvent être traitées par des nœuds volontaires.

---

## 1. En mots simples : Qu'est-ce que JEPA-X et quel est son impact ?

Un grand modèle de langage classique apprend un nouveau métier (ex. cybersécurité, preuves Lean 4 ou solveurs physiques) en écrasant une partie de sa mémoire générale : c'est **l'oubli catastrophique**. De plus, s'il hallucine une formule ou un patch, il n'a aucun juge mathématique ou compilateur pour le corriger.

**JEPA-X** résout ces deux blocages grâce à **quatre percées simples à comprendre** :

1. **Apprendre sans rien oublier ($\ker(V_0)$, projection orthogonale dans l'espace nul)** :  
   On mesure d'abord les directions mathématiques utilisées par le langage courant (`WikiText-2` + `LAMBADA`, regroupées dans une matrice $V_0$). Chaque nouvel adaptateur spécialiste (`~40 Mo` seulement) est ensuite projeté dans le sous-espace perpendiculaire $\ker(V_0)$ via $P_0 = I - V_0^\top V_0$. Résultat : le modèle apprend un métier pointu avec un oubli de prose quasi nul (`||B A V_0^\top|| < 10^{-5}`, dérive `WikiDelta <= +0.001` nat), démontré formellement dans [`JepaLeanMMLeCunSpec.lean`](../lean4/JepaLeanMMLeCunSpec.lean) (`Theorems T1–T26`, `0 sorry`).
2. **Des spécialistes jugés par de vrais compilateurs et solveurs (et non « au feeling »)** :  
   Chaque spécialiste est entraîné par **RL 2 tours (`Oracle-GRPO`)** face à un juge déterministe infalsifiable :
   - **Lean 4 (`v4.34.1`)** et vérificateur `nanoda`,
   - **`gcc -fsanitize=address,undefined` (`ASan`/`UBSan`)**, tests PoC CVE et [`PRSecurityScanner`](../src/hivemind/security/pr_security_scanner.py),
   - **`rustc` + `Verus` / `Z3` SMT** + `cargo test --release`,
   - **`BioPython` + Inria `GUDHI 3.13.0` TDA** + théorèmes génétiques Lean 4,
   - **`rusty-SUNDIALS` (`cvode`/`ida`) + `SciPy DOP853`/Verlet + `SymPy 1.14`** (conservation d'énergie/masse),
   - **`Qiskit 2.6` + `Stim 1.16` QEC + `QuTiP 5.3`**.
3. **La boucle « 2 tours avec vérificateur »** :  
   Les modèles JEPA-X sont entraînés pour lire la trace d'erreur exacte d'un compilateur ou d'un test échoué au tour 1, puis produire une correction chirurgicale au tour 2.
4. **La fusion communautaire de briques de `~40 Mo` sur simple CPU (Théorème $T_{23}$)** :  
   Parce que tous les spécialistes vivent dans le même sous-espace linéaire $\ker(V_0)$, on peut additionner 6 spécialistes distincts sur CPU en quelques secondes (`mean |cos_ij| = 0.02385`, **`99,21 %`** d'énergie spectrale conservée au rang `r=64`, **`99,96 %`** à `r=128`) et exporter un unique modèle quantifié **`Q4_K_M` GGUF (`4 466,1 MiB`)** utilisable sur une machine modeste.

---

## 2. Bilan des progrès & Résultats honnêtes (`JEPA-X v2.0.0`, 5 décembre 2026)

| Spécialiste (`Ollama` / `OpenRouter`) | Cible Wave 2 | Résultat mesuré (`JEPA-X v2.0.0`) | Dépôt Hugging Face | État & Honnêteté scientifique (*Opposite Findings*) |
| :--- | :---: | :--- | :--- | :--- |
| **`hivemind-jepa-x-swarm:v2`** (`hivemind/jepa-x-swarm-v2`) | Fusion 6-voies $T_{23}$ | `mean|cos|=0.02385`, `99.21%` énergie (`r=64`), `1.41e-07` nul-space, GGUF `Q4_K_M` `4 466,1 MiB` | `callensxavier/jepa-x-swarm-fused-v1` | **OPÉRATIONNEL** — Exporté sur CPU (`0 MiB` VRAM GPU). |
| **`hivemind-jepa-physlm:v2`** (`hivemind/jepa-physlm-v2`) | `89,0 %` | **`90,55 / 100`** composite, `87,5 %` T2 Pass@8 (`7/8`), `Sym R@5 = 95,31 %` | `callensxavier/jepa-physlm-sundials-v1` | **ATTEINT (`90,55 >= 89,0 %`)** — *Limite restante :* `phys_test_kepler_conservation` non résolu sur T2. |
| **`hivemind-jepa-biolm:v2`** (`hivemind/jepa-biolm-v2`) | Validé propriétaire | **`100,0 %` Pass@8 T1/T2 (`8/8`)**, `94,84 / 100` composite | `callensxavier/jepa-biolm-v1` | **VALIDÉ PROPRIÉTAIRE** — `BioPython` + `GUDHI` `8/8`, `25/25` pytest + `9/9` théorèmes PSR (`PR #4`). |
| **`JEPA-LeanLM v3`** (`jepa-leanlm:v2`) | Validé propriétaire | **`98,0 %` CVE DPO**, `0.919` LeanTrap AUROC, `100 %` Core + `T1–T26` (`0 sorry`) | `callensxavier/jepa-leanlm-v3` | **VALIDÉ PROPRIÉTAIRE** — Index CPU `:8096` `0 MiB` VRAM, MiniF2F `3,00x` Base. |
| **`hivemind-jepa-seclm:v2`** (`hivemind/jepa-seclm-v2`) | `95,0 %` | Reviewer **`95,0 %`** ; Patcher promu à **`81,80 / 100`** (`75,0 %` T1/T2 Pass@8 `6/8`, soit **`2x` v1**) | `callensxavier/jepa-seclm-v1` | **PARTIEL (Promu v2)** — Gap `13,20 pts` vers `95 %` ; *Opposite Findings :* `cwe787_c_bounded_concat_test`, `cwe611_py_xml_xxe_test`. |
| **`hivemind-jepa-rustlm:v2`** (`hivemind/jepa-rustlm-v2`) | `98,0 %` | **`97,60 / 100`** composite (`100 %` Verus+Z3 T2, `95,83 %` HumanEval-rs) | `callensxavier/jepa-rustlm-verus-v1` | **PARTIEL (`-0,40 pt`)** — En attente Wave 3 suite à l'arrêt de l'entraînement GPU. |
| **`hivemind-jepa-quantumlm:v2`** (`hivemind/jepa-quantumlm-v2`) | `80,0 %` | **`51,41 / 100`** composite (`12,5 %` T1 / `62,5 %` T2, `Sym R@5 = 84,4 %`) | `callensxavier/jepa-quantumlm-v1` | **PARTIEL (`-28,59 pts`)** — En attente Wave 3 (priorité post-arrêt T4). |

**Ce qui a déjà été prouvé sur vos projets publics réels (`2 121` paires minées, `5` Pull Requests vérifiées) :**
- [`rusty-SUNDIALS`](https://github.com/xaviercallens/rusty-SUNDIALS) PR `#94` (`4/4` invariants physiques dont Robertson `2.89e-15` + `113/113` tests cœur),
- [`SocrateAI-Scientific-Agora-K3-DarkMatter`](https://github.com/xaviercallens/SocrateAI-Scientific-Agora-K3-DarkMatter) PR `#106` (Lean v4.34.0 + Verlet/Friedmann),
- [`SocrateAI-Scientific-Genetic`](https://github.com/xaviercallens/SocrateAI-Scientific-Genetic) PR `#4` (`9/9` théorèmes `PSR` Lean `0 sorry` + `25/25` pytest),
- [`triangular-universal-optimality-lean`](https://github.com/xaviercallens/triangular-universal-optimality-lean) PR `#5` (`0 sorry`),
- `HiveMind` & `xPersonaShield` (`PRSecurityScanner` `risk_score = 0`).

---

## 3. Comment les utiliser au mieux sur VOS projets

### 3.1 Quel spécialiste choisir pour chacun de vos projets ?

| Vos dépôts / tâches | Modèle Ollama v2 (`127.0.0.1:11434`) | ID Routeur `:8094` / OpenRouter | Vérificateur déterministe à brancher |
| :--- | :--- | :--- | :--- |
| **`HiveMind` / `xPersonaShield` (audit PR, C/Python CWE)** | `hivemind-jepa-seclm:v2` | `hivemind/jepa-seclm-v2` | `PRSecurityScanner` · `gcc -fsanitize=address,undefined` · [`seclm_cve_oracle_verifier.py`](../scripts/seclm_cve_oracle_verifier.py) |
| **`rusty-SUNDIALS` (`cvode`/`ida`), `fenris-cmrr`, Rust/Verus** | `hivemind-jepa-rustlm:v2` | `hivemind/jepa-rustlm-v2` | `cargo test --release` · `cargo clippy` · `Verus` + `Z3` |
| **`DualScaleSimulator`, `K3-DarkMatter`, physique/astro ODE** | `hivemind-jepa-physlm:v2` | `hivemind/jepa-physlm-v2` | [`physlm_sundials_oracle_verifier.py`](../scripts/physlm_sundials_oracle_verifier.py) · `SciPy DOP853` · `SymPy` |
| **`SocrateAI-Scientific-Genetic`, génomique & TDA** | `hivemind-jepa-biolm:v2` | `hivemind/jepa-biolm-v2` | [`biolm_genomics_oracle_verifier.py`](../scripts/biolm_genomics_oracle_verifier.py) · `BioPython` · `GUDHI` |
| **`triangular-universal-optimality-lean`, preuves Lean 4** | `jepa-leanlm:v2` | `/v2/jepa/prove` (`:8094`) | `lake env lean <Fichier>.lean` (`0 sorry`) |
| **`SocrateAI-Scientific-QuantumComputing`, Qiskit/Stim/QuTiP** | `hivemind-jepa-quantumlm:v2` | `hivemind/jepa-quantumlm-v2` | [`quantumlm_oracle_verifier.py`](../scripts/quantumlm_oracle_verifier.py) |
| **Tâche mixte ou routage automatique multi-domaines** | `hivemind-jepa-x-swarm:v2` | `hivemind/jepa-x-swarm-v2` | Détection automatique via [`jepa_x_specialist_router.py`](../src/hivemind/jepa/jepa_x_specialist_router.py) |

### 3.2 Règle d'or : toujours brancher la boucle « 2 tours avec vérificateur »

Ne prenez jamais la 1ʳᵉ réponse brute sans la passer au vérificateur. La boucle exacte reproduit l'entraînement `GRPO 2 tours` :

```mermaid
sequenceDiagram
    participant U as Dev / Agent
    participant R as Routeur JEPA-X (:8094)
    participant O as Ollama Specialist (keep_alive=0)
    participant V as Vérificateur Déterministe

    U->>R: POST /v2/jepa-x/route (prompt)
    R-->>U: spécialiste + commande oracle
    U->>O: Tour 1 (génération candidate, keep_alive=0)
    O-->>U: Code / preuve / patch Tour 1
    U->>V: Exécute test (pytest / cargo / gcc ASan / lake lean)
    alt Succès au Tour 1
        V-->>U: PASS (validé formellement)
    else Trace d'erreur précise
        V-->>U: Diagnostic exact (ligne, invariant, assertion)
        U->>R: POST /v2/jepa-x/repair-prompt
        R-->>U: Messages formatés Tour 2
        U->>O: Tour 2 (réparation ciblée, keep_alive=0)
        O-->>U: Correctif Tour 2
        U->>V: Re-vérification déterministe finale
    end
```

**Exemple Python prêt à l'emploi (CPU-safe, libère la VRAM immédiatement avec `"keep_alive": 0`) :**

```python
import json
import urllib.request
from hivemind.jepa.jepa_x_specialist_router import (
    build_jepa_x_turn2_repair_messages,
    resolve_jepa_x_inference_route,
)

def ask_ollama_polite(tag: str, messages: list[dict[str, str]]) -> str:
    payload = json.dumps({
        "model": tag,
        "messages": messages,
        "stream": False,
        "keep_alive": 0,  # Libère immédiatement le GPU après la réponse
        "options": {"temperature": 0.15, "num_ctx": 4096},
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))["message"]["content"]

prompt = "Fix heap buffer overflow in copy_tag() and check dst_sz > 0 with ASan."
route = resolve_jepa_x_inference_route("hivemind/jepa-x-swarm-v2", prompt)
turn1 = ask_ollama_polite(route["ollama_tag"], [{"role": "user", "content": prompt}])

# Exemple après échec du compilateur / vérificateur au Tour 1 :
verifier_error = "AddressSanitizer: heap-buffer-overflow on READ of size 1 at line 14"
repair_pkg = build_jepa_x_turn2_repair_messages(
    prompt=prompt,
    turn1_candidate=turn1,
    verifier_diagnostic=verifier_error,
)
turn2 = ask_ollama_polite(repair_pkg["ollama_tag"], repair_pkg["messages"])
```

### 3.3 Appeler le routeur automatique HiveMind (`127.0.0.1:8094`)

Le serveur [`jepa_leanlm_server.py`](../src/hivemind/jepa/jepa_leanlm_server.py) et le catalogue [`catalog.py`](../src/hivemind/router/catalog.py) exposent directement les routes JEPA-X v2 :

```bash
# 1. Lister les spécialistes, leurs scores Wave 2 et les vérificateurs recommandés
curl -s http://127.0.0.1:8094/v2/jepa-x/models | jq .

# 2. Obtenir le routage optimal (ou la fusion linéaire T23 multi-domaines) sans charger de GPU
curl -s -X POST http://127.0.0.1:8094/v2/jepa-x/route \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Prove energy conservation in rusty-SUNDIALS symplectic Verlet step"}' | jq .

# 3. Formater un prompt Tour 2 à partir d'une trace d'échec vérificateur
curl -s -X POST http://127.0.0.1:8094/v2/jepa-x/repair-prompt \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Integrate Van der Pol stiff ODE with DOP853 rtol=1e-10",
    "turn1_candidate": "solve_ivp(f, [0, 10], y0)",
    "verifier_diagnostic": "AssertionError: max conservation error 2.3e-3 > 1e-6 (missing method=DOP853)"
  }' | jq .

# 4. Inférence compatible OpenAI via le routeur HiveMind
curl -s -X POST http://127.0.0.1:8094/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "hivemind/jepa-x-swarm-v2",
    "messages": [{"role": "user", "content": "Patch unsafe snprintf format string in C"}],
    "keep_alive": 0
  }' | jq .
```

### 3.4 Coexistence GPU courtoise (`Tesla T4` / `OrgaGemma` / `RTX 2070`)

- **Priorité aux autres charges GPU** : en présence d'un autre job prioritaire (ex. `OrgaGemma` biologie sur T4), utilisez `"keep_alive": 0` (ou l'exécution CPU pure `CUDA_VISIBLE_DEVICES=""` / `num_gpu: 0`) afin de maintenir un plancher strict `>= 4 300 MiB` de VRAM libre.
- **Embedder Lean 4 zéro-VRAM** : `:8096` (`jepa-leanlm-v2-infonce:latest`) reste 100 % CPU (`0 MiB` VRAM).

### 3.5 Télécharger et publier les modèles sur Ollama (`hf.co` en direct & `ollama.com/callensxavier`)

Les modèles quantifiés `GGUF` JEPA-X v2 et JEPA-LeanLM v3 sont publiés et configurés avec le template officiel **Qwen2.5-Coder ChatML + FIM** (`<|im_start|>`, `<|im_end|>`, `<|fim_prefix|>`) et documentés dans [`JEPA_X_OLLAMA_PUBLICATION_RECEIPT.json`](../artifacts/experiments/JEPA_X_OLLAMA_PUBLICATION_RECEIPT.json) :

1. **Exécution publique immédiate sur n'importe quelle machine via Ollama (`hf.co`)** :
   Les 3 manifestes OCI Hugging Face (`https://huggingface.co/v2/callensxavier/.../manifests/latest`) sont actifs (`HTTP 200`, `manifest_ready: true`) :
   ```bash
   # Essaim fédéré 6-voies JEPA-X v2 (7.6B Q4_K_M, 4 466,1 MiB)
   ollama run hf.co/callensxavier/jepa-x-swarm-v2-gguf

   # Prouveur formel Lean 4.34.1 JEPA-LeanLM v3 (7.6B Q4_K_M, 4 466,1 MiB)
   ollama run hf.co/callensxavier/jepa-leanlm-v3-7b-gguf

   # Prouveur rapide Edge JEPA-LeanLM v3 (1.54B Q8_0, 1 570,3 MiB)
   ollama run hf.co/callensxavier/jepa-leanlm-v3-1.5b-gguf
   ```
   Les 5 profils spécialistes (`hivemind-jepa-physlm:v2`, `rustlm:v2`, `seclm:v2`, `biolm:v2`, `quantumlm:v2`) se créent en 1 seconde sans retélécharger les poids grâce aux fichiers [`modelfiles/Modelfile.*`](https://huggingface.co/callensxavier/jepa-x-swarm-v2-gguf) fournis sur le dépôt GGUF.

2. **Publication sur le registre officiel `ollama.com/callensxavier/*` (16 tags déjà préparés)** :
   Tous les paquets portables (`Modelfile`, `Modelfile.hf`, `system`, `template`, `params.json`, `README_ollama_hub.md`) et les `16` tags locaux `callensxavier/*` (`jepa-x-swarm`, `jepa-physlm`, `jepa-rustlm`, `jepa-seclm`, `jepa-biolm`, `jepa-quantumlm`, `jepa-leanlm`, `jepa-leanlm-edge`) sont déjà construits via [`publish_jepa_x_ollama.py`](../scripts/publish_jepa_x_ollama.py). Après une connexion interactive unique sur la machine (`ollama signin`), la publication directe s'effectue via :
   ```bash
   CUDA_VISIBLE_DEVICES="" bash /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/ollama_release_bundles/push_all_ollama_hub.sh
   ```

---

## 4. Comment utiliser JEPA-X pour d'autres cas d'usage (Entreprises, Communauté, Recherche & Agents)

1. **Cybersécurité confidentielle sur site en entreprise (DevSecOps On-Prem)**  
   Des banques, hôpitaux, équipes défense ou éditeurs logiciels qui ne peuvent pas envoyer leur code propriétaire vers des API cloud externes déploient **`hivemind-jepa-seclm:v2`** sur une simple machine interne (`~4,5 Go` GGUF `Q4_K_M`, 100 % hors-ligne). Branché en CI locale avec **`ASan`/`UBSan` + `PRSecurityScanner` + boucle 2 tours**, il trie les failles CWE sur chaque Pull Request (`95 %` Reviewer) et propose des correctifs compilés et testés avant toute revue humaine.
2. **Logiciels critiques & jumeaux numériques industriels (Robotique, Énergie, Aérospatial)**  
   La combinaison **`JEPA-RustLM / Verus`** (code système sans dépassement d'entier ni erreur mémoire, prouvé sous Z3 SMT) + **`JEPA-PhysLM`** (schémas numériques symplectiques / `rusty-SUNDIALS` respectant la conservation d'énergie, de masse et d'impulsion) permet de fiabiliser des contrôleurs embarqués, des réseaux électriques ou des simulateurs mécaniques à moindre coût.
3. **Entraînement communautaire fédéré sur `HiveMind@Home` (Levier stratégique principal)**  
   Grâce à la fermeture linéaire dans $\ker(V_0)$ (**Théorème $T_{23}$**), `10`, `15` ou `20` contributeurs de la communauté peuvent chacun entraîner une nouvelle spécialité métier (chimie moléculaire `RDKit`, finance quantitative, SQL optimisé par `EXPLAIN`, contrats intelligents `Foundry`/`Catala`, électronique, conformité `OPA/Rego`) sur une carte graphique grand public (`8–12 Go` VRAM).  
   Au lieu d'échanger un modèle complet de `15 Go`, chaque volontaire soumet un **petit adaptateur $\ker(V_0)$ de `~40 Mo`** vérifié par :
   - orthogonalité `||B A V_0^\top|| < 10^{-5}`,
   - non-régression prose `WikiDelta / LambDelta <= +0.005`,
   - oracle déterministe du domaine + `PRSecurityScanner` (`risk_score = 0`).  
   HiveMind fusionne linéairement ces briques sur CPU en quelques secondes pour obtenir un essaim à `15–20+` spécialités sans supercalculateur et dans la limite budgétaire GCP de `150 $/mois`.
4. **Garde-fou formel « anti-hallucination » devant n'importe quel pipeline d'agents IA**  
   Dans des workflows d'agents autonomes (R&D pharmaceutique, ingénierie scientifique, audit de code, assistants mathématiques), JEPA-X agit comme **filtre d'admissibilité épistémique** en bout de chaîne : un agent généraliste propose une hypothèse ou un patch, puis JEPA-X + l'oracle déterministe rejettent automatiquement toute sortie qui viole une preuve formelle, une unité physique, une contrainte topologique (`GUDHI`) ou un test de non-régression mémoire (`ASan`).
5. **Science ouverte & reproductibilité académique (*Organon Biosymbolicum*)**  
   Toutes les définitions de tâches, traces *Opposite Findings* (ce qui échoue explicitement, pas seulement les succès), poids `1.54B`/`7.62B`, scripts d'oracles et sommes cryptographiques sont archivés sur Zenodo ([`10.5281/zenodo.24868986`](https://doi.org/10.5281/zenodo.24868986)) et Hugging Face pour un audit pair-à-pair reproductible sur CPU ou T4.
