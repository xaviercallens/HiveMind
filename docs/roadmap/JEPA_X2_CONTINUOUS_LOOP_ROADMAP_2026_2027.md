# JEPA-X² (`JEPA-X^2`) — Continuous Improvement Roadmap, Goals & Step-by-Step GPU-Train / CPU-Infer Workflow (2026–2027)

**Date :** 2026-12-16  
**Statut :** Actif — post-fusion des PRs `#1160`, `#1161`, `#1163`–`#1168` (`main @ 22051cb`) et PR `#1169` (`JEPA-X²` + certification par intervalles DiLoCo, `3/3 pass`).  
**Feuille de route parent :** [`JEPA_X_MULTI_DOMAIN_ROADMAP_2026.md`](./JEPA_X_MULTI_DOMAIN_ROADMAP_2026.md)  
**Orchestrateur exécutable :** [`src/hivemind/jepa/jepa_x2_continuous_pipeline.py`](../../src/hivemind/jepa/jepa_x2_continuous_pipeline.py) · **CLI :** [`scripts/run_jepa_x2_continuous_campaign.py`](../../scripts/run_jepa_x2_continuous_campaign.py) · **Workflow JSON :** [`workflows/jepa_x2_gpu_train_cpu_infer_workflow.json`](../../workflows/jepa_x2_gpu_train_cpu_infer_workflow.json)

---

## 1. Principe directeur : GPU éphémère pour l'entraînement, CPU zéro-VRAM pour l'inférence

Cette feuille de route organise les futures campagnes **JEPA-X²** sous forme d'une **boucle continue réaliste, frugale et auditable**, respectant strictement la gouvernance `AGENTS.md` :

1. **Zéro entraînement from scratch** : chaque étape reprend par *warm-start* les checkpoints $\ker(V_0)$ déjà entraînés lors des campagnes précédentes (`callensxavier/*` sur Hugging Face et stockage local `hivemind_lean4_jepa/`).
2. **GPU exclusivement pour l'entraînement** :
   - Priorité 1 : **RTX 2070 locale gratuite** (`0,00 USD/h`, échelle `1.5B` / validation rapide `M4.2`).
   - Priorité 2 : **Tesla T4 Spot locale** en fenêtre polie (`>= 4 300 MiB` VRAM libre, interdiction absolue de modifier `/opt/hivemind/t4/`).
   - Priorité 3 : **VM GCP Spot auto-destructrice** via [`scripts/run_ephemeral_gcp_spot_posttrain.sh`](../../scripts/run_ephemeral_gcp_spot_posttrain.sh) (`--provisioning-model=SPOT`, `--instance-termination-action=DELETE`, `--max-run-duration <= 6h`, aucune IP statique payante, zéro Cloud TPU On-Demand).
   - **Coût plafond d'un cycle complet 6 domaines (`14 h` max)** : **`1,96 USD` sur Spot T4** (`0,14 USD/h`) ou **`3,92 USD` sur Spot L4** (`0,28 USD/h`) — soit **`1,3 %` à `2,6 %`** du budget mensuel GCP de **`150 USD/mois`**.
3. **CPU exclusivement pour l'inférence et la vérification** :
   - Inférence GGUF (`Q8_0` / `Q4_K_M`) sous Ollama avec `CUDA_VISIBLE_DEVICES=""` et `OLLAMA_NUM_GPU=0` (`0 MiB` VRAM GPU).
   - Routage certifié sans PyTorch **JEPA-X²** (`int8` E8 doublé, compression `7,489×`, `93,75 %` certifiés directement, `0` erreur de routage vs FP64) et fusion orthogonale `TSV-M` dans $\ker(V_0)$.
   - Vérification 100 % déterministe sur CPU par les oracles compilateurs/solveurs (`lake env lean`, `python_jepa_x2_oracle_verifier.py`, `rustc`/`Verus`/`Z3`, `BioPython`/`GUDHI`, `rusty-SUNDIALS`/`SymPy`/`SciPy`, `Qiskit`/`Stim`/`QuTiP`).
4. **Rigueur anti-surapprentissage (leçons de l'audit du 13–14 décembre 2026)** :
   - Découpage strictement disjoint `train / validation / test` (`assign_deterministic_split != "train"`).
   - Minimum **`>= 12` tâches de validation** (garde issue de l'amendement BioLM B2) et évaluation finale sur **moyenne de `5` graines** (jamais sur le meilleur tirage unique).

---

## 2. Architecture de la boucle continue (Workflow en 5 phases par domaine)

```mermaid
flowchart LR
    A["Phase A — Préparation CPU\n(0 MiB GPU)\nDéduplication + Splits >=12 val\n+ Warm-start .pt"] --> B["Phase B — Entraînement GPU Spot\n(T4/L4 Spot ou RTX 2070)\nker(V_0) RFT + DPO + P_0-GRPO\n+ Sync GCS toutes les 5 min"]
    B --> C["Phase C — Libération GPU + Export CPU\nAuto-delete Spot VM\nExport GGUF Q4_K_M/Q8_0\n+ Inférence CPU (0 MiB VRAM)"]
    C --> D["Phase D — Oracles CPU & 5 Gates\n2-Turn Repair + 5 graines\n||BAV_0^T|| < 1e-5, Prose <= 0.005\nRankMe >= 85"]
    D -->|Gates OK + Gain| E["Phase E — Promotion & Fusion JEPA-X^2\nCliquet monotone + TSV-M ker(V_0)\n+ Reçu SHA-256 -> Domaine suivant"]
    D -->|Sous Gate 1 / Échec| A
```

---

## 3. Ordre canonique des 6 étapes (`Lean → Python → Rust → Bio → Physics → Quantum`)

Chaque étape hérite des checkpoints déjà produits par les campagnes précédentes et ne promeut vers l'étape suivante qu'après validation des 5 gates :

| Étape | Domaine | Checkpoint warm-start existant (campagnes précédentes) | Tag CPU Ollama (GGUF) | Base honnête post-audit | Gate 1 (Intermédiaire) | Objectif Prod (5 graines) | Budget GPU Spot max | Oracle CPU déterministe (`0 MiB` VRAM) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **Lean 4** (`lean4`) | `callensxavier/jepa-leanlm-v3` (`jepa_leanlm_run8d_7b_p0_kernel_grpo.pt`, `run8f_15b`) | `jepa-leanlm:v2` (`Q8_0`) | `69,68 %` *(Trap v3 CPU prep ; `30/30` T1–T30 `0 sorry`)* | **`80,0 %`** | **`90,0 %`** | `3 h` (`0,42 USD` T4) | [`benchmark_lean_trap_v3.py`](../../scripts/benchmark_lean_trap_v3.py) + `lake env lean` |
| **2** | **Python** (`python`) | `callensxavier/jepa-seclm-v1` (`jepa_security_v2_7b_p0.pt`, `jepa_seclm_15b_p0.pt`) | `hivemind-jepa-seclm:v2` (`Q4_K_M`) | `81,80 %` *(Patcher `6/8`, CVE AUROC `0,9257` ; écart XXE `cwe611`)* | **`88,0 %`** | **`95,0 %`** | `2 h` (`0,28 USD` T4) | [`python_jepa_x2_oracle_verifier.py`](../../scripts/python_jepa_x2_oracle_verifier.py) (`12` tâches) |
| **3** | **Rust** (`rust_verus`) | `callensxavier/jepa-rustlm-verus-v1` (`jepa_rust_verus_v2_7b_p0.pt`, `jepa_rustlm_15b_p0.pt`) | `hivemind-jepa-rustlm:v2` (`Q4_K_M`) | `97,60 %` *(Verus+Z3 `8/8`, HumanEval-rs `23/24`, `-0,40 pt`)* | **`98,0 %`** | **`99,0 %`** | `2 h` (`0,28 USD` T4) | [`rust_verus_oracle_verifier.py`](../../scripts/rust_verus_oracle_verifier.py) + `cargo test` |
| **4** | **Bio** (`bio`) | `callensxavier/jepa-biolm-v1` (`jepa_bio_v2_7b_p0.pt`, `jepa_biolm_15b_p0.pt`) | `hivemind-jepa-biolm:v2` (`Q4_K_M`) | `85,48 %` *(moyenne 5 graines ; B1 `78,30` rejeté pour surapprentissage)* | **`89,0 %`** | **`93,0 %`** | `2 h` (`0,28 USD` T4) | [`biolm_oracle_verifier.py`](../../scripts/biolm_oracle_verifier.py) (BioPython + GUDHI) |
| **5** | **Physics** (`phys`) | `callensxavier/jepa-physlm-sundials-v1` (`jepa_phys_v2_7b_p0.pt`, `jepa_physlm_15b_p0.pt`) | `hivemind-jepa-physlm:v2` (`Q4_K_M`) | `90,55 %` *(tirage unique à re-mesurer sur 5 graines ; écart Kepler)* | **`89,0 %`** | **`93,0 %`** | `2 h` (`0,28 USD` T4) | [`physlm_sundials_oracle_verifier.py`](../../scripts/physlm_sundials_oracle_verifier.py) |
| **6** | **Quantum** (`quantum`) | `callensxavier/jepa-quantumlm-v1` (`jepa_quantum_v2_7b_p0.pt`, `jepa_quantumlm_15b_p0.pt`) | `hivemind-jepa-quantumlm:v2` (`Q4_K_M`) | `36,41 %` *(part modèle réelle sur 5 graines, hors 15 pts présence fichier)* | **`65,0 %`** | **`80,0 %`** | `3 h` (`0,42 USD` T4) | [`quantumlm_oracle_verifier.py`](../../scripts/quantumlm_oracle_verifier.py) (Qiskit/Stim/QuTiP) |
| **Total** | **Cycle complet 6 étapes** | **6 dépôts HF existants (`~40 Mo` par adaptateur `P_0`)** | **Routeur `JEPA-X²` + `TSV-M`** | — | — | **6/6 promus** | **`14 h` max (`1,96 USD` T4 / `3,92 USD` L4)** | **`0 MiB` VRAM GPU en inférence** |

---

## 4. Workflow opérationnel pas à pas (commandes prêtes à l'emploi)

### Étape 0 — Pré-vol CPU & audit FinOps (exécutable immédiatement sur toute machine CPU)
```bash
CUDA_VISIBLE_DEVICES="" uv run --no-sync python scripts/run_jepa_x2_continuous_campaign.py --mode plan --gpu t4
CUDA_VISIBLE_DEVICES="" uv run --no-sync python scripts/run_jepa_x2_continuous_campaign.py --mode emit-gpu-commands --gpu t4
```

### Boucle standard répétée pour chaque domaine `d` dans `(lean4, python, rust_verus, bio, phys, quantum)`

1. **Préparation CPU (`0 MiB` VRAM)** :
   - Récupérer le checkpoint déjà entraîné depuis Hugging Face (`hf download <hf_repo> <warmstart_ckpt>`).
   - Vérifier l'oracle CPU déterministe localement (`CUDA_VISIBLE_DEVICES="" uv run --no-sync python <cpu_oracle_script>`).
   - Dédupliquer le corpus train/val/test (`>= 12` tâches de validation disjointes).
2. **Entraînement GPU éphémère (Spot T4/L4 ou RTX 2070 locale)** :
   - Lancer [`scripts/run_ephemeral_gcp_spot_posttrain.sh`](../../scripts/run_ephemeral_gcp_spot_posttrain.sh) avec `--gpu t4` (ou `l4`), `--domain <d>`, `--max-hours 2..3`.
   - Warm-start sur le checkpoint existant (`--init-checkpoint`), AMP sûr (`float16` master FP32 sur T4/RTX 2070, `bfloat16` sur L4), projection orthogonale stricte $P_0 = I - V_0^\top V_0$ + réparation 2-tours guidée par l'oracle + compression DiLoCo certifiée par intervalles (`diloco_interval_certifier.py`) si plusieurs nœuds contribuent.
   - Sauvegarde automatique toutes les 5 minutes vers le datalake GCS privé puis **auto-destruction garantie de la VM Spot** en fin d'exécution (`trap self_destruct EXIT` + `--max-run-duration`).
3. **Inférence CPU & Audit 5-Gates (`0 MiB` VRAM)** :
   - Exporter l'adaptateur promu en GGUF (`Q4_K_M` / `Q8_0`) sur CPU et valider sous Ollama (`CUDA_VISIBLE_DEVICES="" OLLAMA_NUM_GPU=0 ollama run <tag> --keepalive 0`).
   - Évaluer sur **5 graines** contre l'oracle CPU déterministe et passer le cliquet monotone [`evaluate_stage_promotion_gate`](../../src/hivemind/jepa/jepa_x2_continuous_pipeline.py) :
     - Gate 1 : $\max_\ell \|B_\ell A_\ell V_{0,\ell}^\top\|_F < 10^{-5}$
     - Gate 2 : dérive Dual-Prose (`WikiText-2` + `LAMBADA`) $\le +0,005$ nat
     - Gate 3 : `RankMe >= 85,0` (aucun effondrement dimensionnel)
     - Gate 4 : `>= 5` graines, `>= 12` tâches de validation, `0` fuite train/test, gain monotone `> 0`
     - Gate 5 : inférence CPU vérifiée à `0 MiB` VRAM GPU, `PRSecurityScanner risk=0`, `0` jeton privé.
4. **Re-fusion **JEPA-X²** (`TSV-M` dans $\ker(V_0)$) & passage à l'étape suivante** :
   - Recalibrer la banque de centroïdes E8 `int8` dans `jepa_x2_router.py`, vérifier la fusion Top-2 `TSV-M` (`||Delta W V_0^T||_F < 1e-11`, gain anti-dilution > moyenne uniforme) et sceller le reçu SHA-256 avant de lancer le domaine suivant.

---

## 5. Critères d'arrêt (Kill Criteria) & Planification réaliste par sprints

| Sprint | Étapes ciblées | Objectif mesurable (reçu SHA-256) | Critère d'arrêt / repli (`HOLD` ou `RETRY`) |
| :--- | :--- | :--- | :--- |
| **Sprint 1 (Semaines 1–2)** | **1. Lean 4** + **2. Python** | Trap v3 dédupliqué `>= 80 %` (`lemma_subst >= 0,70`) ; Oracle Python `12/12` `>= 88 %` (XXE `cwe611` clos) | Si `lemma_subst < 0,60` ou régression CVE Reviewer (`< 0,92`), bloquer la promotion et miner des négatifs durs 2-tours (`RETRY`). |
| **Sprint 2 (Semaines 3–4)** | **3. Rust** + **4. Bio** | Rust/Verus 5 graines `>= 98,0 %` (`+0,40 pt`) ; Bio B2 (`>= 12` val) 5 graines `>= 89,0 %` | Si `val` B2 diverge de `test` de `> 5 pts`, élargir les tâches de validation avant toute nouvelle dépense GPU. |
| **Sprint 3 (Semaines 5–6)** | **5. Physics** + **6. Quantum** | Physics 5 graines `>= 89,0 %` + Kepler clos ; Quantum part modèle réelle `36,41 -> >= 65,0 %` (puis `80 %`) | Si Quantum reste `< 55 %` après 1 cycle Spot (`3 h`), augmenter le corpus dédupliqué Qiskit/Stim sur CPU (`N > 400`) avant un second cycle GPU. |
| **Sprint 4 (Continu)** | **Boucle JEPA-X² globale** | Re-fusion `TSV-M` 6 domaines + déploiement CPU Cloud Run (`--min-instances=0`) + DiLoCo E8 multi-nœuds | Aucune dépense GCP `> 150 USD/mois` ; chaque VM Spot vérifiée `TERMINATED/DELETED` via `scripts/release_gcp_gpu_and_cpu_vms.sh`. |
