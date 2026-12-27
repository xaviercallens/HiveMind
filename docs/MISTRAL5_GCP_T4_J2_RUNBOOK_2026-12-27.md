# Runbook J+2 — Préparation GCP Tesla T4 (`2026-12-27`, `07:00–16:00 UTC`) pour NemoChonk `Nano-Light-31%`

- **Date de préparation (CPU uniquement)** : 2026-12-25 (`t4_gpu_used_mib = 0`, aucun label `agora:t4` posé avant le « go » du propriétaire)
- **Date d'exécution cible (J+2)** : **dimanche 27 décembre 2026**, fenêtre diurne **`07:00–16:00 UTC`** (jamais la nuit `17:00–07:00 UTC`)
- **Nœud cible GCP** : `socreateai-agora-hermes-node1` (`zone: us-east4-b`, `project: gen-lang-client-0625573011`, `n1-standard-8` + `1× nvidia-tesla-t4`, `--provisioning-model=SPOT`)
- **Modèle & licence** : `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`SCIENTIFIC_RESEARCH_LOCAL_HARNESS`, Mistral 5 Ecosystem Open-Weight License §3(a)/§2(a), aucune API publique MaaS)
- **Reçu pré-vol CPU scellé** : `artifacts/experiments/E_M5_GCP_T4_J2_PREFLIGHT_2026-12-25.json` (`receipt_sha256: 09f799da560bb350e2f312bf094f7eba4388327505f38aab31fd91cc83a32a09`)

---

## 1. Avantage Tesla T4 vs RTX 2080 : `100 % VRAM` avec marge au-dessus de `4 300 MiB`

Le binaire compilé avec `nvcc -O3 -arch=sm_75` à partir du header `src/hivemind/compress/kernels/rtx2080_leech36_e8_gemv.cuh` (déjà validé bit-exact via `g++ -O3`, écart `< 1e-6`) tourne nativement sans modification sur la **Tesla T4 (`SM 7.5` Turing)**.

| Budget mémoire (`nano-light-31pct-leech-1.5bpw`, 160/512 experts) | RTX 2080 (8 Go VRAM + 32 Go DDR4) | GCP Tesla T4 (15 360 MiB VRAM) |
| :--- | :--- | :--- |
| Poids packés Leech-36 (`1,500 bpw` payload, 0 octet LUT) | `4,22 GiB` GPU + `4,80 GiB` DDR4 | **`9 431 MiB` (`9,21 GiB`) 100 % VRAM** |
| Cache KV FP8 / $A_2$-RoPE + contexte CUDA | inclus en VRAM | **`512 MiB`** |
| **VRAM totale projetée** | `~6,0 GiB` (`< 7,17 GiB`) | **`9 943 MiB`** (`0` offload DDR4) |
| **VRAM libre restante** | `~1,2 GiB` | **`5 417 MiB`** (**`+1 117 MiB`** au-dessus du plancher `4 300 MiB`) |
| Certification formelle | Lean 4 `LeechNemoChonkCert.lean` | Lean 4 `nano_light_31pct_t4_vram_guard` (0 `sorry`) |

---

## 2. Gouvernance coûts GCP & règles `AGENTS.md` (budget mensuel `150 USD`)

Tarifs Spot épinglés de `scripts/d1_cost_estimate.py` (`us-east4` / `us-central1`) :

| Poste (Spot `socreateai-agora-hermes-node1`) | Taux horaire | Run 2 h (J+2) | Run 4 h max |
| :--- | ---: | ---: | ---: |
| `n1-standard-8` (Spot) | `0,076 USD/h` | `0,152 USD` | `0,304 USD` |
| `1× nvidia-tesla-t4` (Spot) | `0,110 USD/h` | `0,220 USD` | `0,440 USD` |
| IPv4 externe éphémère (`0` IP statique réservée) | `0,005 USD/h` | `0,010 USD` | `0,020 USD` |
| **Total marginal** | **`0,191 USD/h`** | **`0,382 USD`** | **`0,764 USD`** |

Garde-fous appliqués **fail-closed** dans `src/hivemind/compress/gcp_t4_nemochonk_preflight.py` :
1. **Répertoire protégé** : refus immédiat de tout chemin de travail/cache/sortie sous `/opt/hivemind/t4/`.
2. **Plancher VRAM** : arrêt immédiat si `nvidia-smi` rapporte `< 4 300 MiB` libres ou si un autre modèle occupe la carte (ne jamais décharger le modèle d'une autre session).
3. **Fenêtre horaire** : exécution autorisée uniquement entre **`07:00` et `16:00 UTC`**.
4. **Zéro fallback CPU silencieux (`LL-42-e`)** : `--run-on-t4-require-gpu` renvoie `exit 2` sans `Tesla T4` + `nvcc` + `--autostop-armed`.
5. **Auto-stop VM obligatoire** : piège `trap` garantissant l'arrêt de la VM Spot dès la fin du script + vérification `gcloud compute addresses list` (`0` IP statique `RESERVED`).

---

## 3. Séquence Jour J+2 (`2026-12-27`, `07:00–16:00 UTC`) — copier-coller

### Étape 0 — Pré-vol CPU & vérification absence d'IP statique orpheline (avant démarrage VM)

```bash
uv run python scripts/prepare_gcp_t4_j2_nemochonk.py
gcloud compute addresses list --project=gen-lang-client-0625573011
```

### Étape 1 — Démarrer la VM Spot `socreateai-agora-hermes-node1` & armer l'auto-stop

```bash
gcloud compute instances start socreateai-agora-hermes-node1 \
  --zone=us-east4-b --project=gen-lang-client-0625573011
```

### Étape 2 — Sur `socreateai-agora-hermes-node1` (hors `/opt/hivemind/t4/`, avec piège auto-stop)

```bash
# Prendre le verrou GPU partagé (Agora-Hermes), puis armer l'arrêt automatique en fin de job :
trap 'gcloud compute instances stop socreateai-agora-hermes-node1 --zone=us-east4-b --project=gen-lang-client-0625573011 --quiet' EXIT

cd ~/HiveMind
git fetch origin && git checkout agora/agy/mistral5-nemochonk-integration-study

# 1) Benchmark noyau CUDA SM 7.5 Leech-36 (fail-closed : refuse tout fallback CPU)
uv run python scripts/prepare_gcp_t4_j2_nemochonk.py \
  --run-on-t4-require-gpu \
  --autostop-armed \
  --work-dir /var/tmp/hivemind_m5_t4 \
  --producer claude-t4-socreateai-agora-hermes-node1 \
  --verifier agy-cpu-v2
```

### Étape 3 — Phase 2 pré-enregistrée (`PREREG_E_M5_NANO_LIGHT_LATTICE_2026-12-25.json`)

Si le benchmark `t4_sm75_hardware_receipt.json` valide (`cuda_active: true`, `min_free_vram_mib >= 4300`, débit `tok/s` conforme), enchaîner sur le split disjoint Quantum/CWE/Bio :
- Charger les poids calibrés `nano-light-31pct-leech-1.5bpw` (`9,21 GiB`, 160/512 experts scientifiques) issus de la Phase 1 (ou calibrés en streaming 1 shard à la fois dans `/var/tmp/hivemind_m5_t4`).
- Exécuter l'évaluation appariée **McNemar vs `qwen3.5:9b`** derrière la porte GWAYA fail-closed.
- **Critères d'arrêt (kill criteria)** :
  - Taux `false-VERIFIED` GWAYA `> 10,0 %` sur tâches scientifiques tenues à l'écart.
  - VRAM libre `< 4 300 MiB` ou OOM.
  - Échec à battre `qwen3.5:9b` (`MET 7,5 %`) au test apparié de McNemar.

### Étape 4 — Validation indépendante (`Producer != Verifier`) & arrêt vérifié

1. Vérifier que la VM Spot est bien en état `TERMINATED` (`gcloud compute instances describe socreateai-agora-hermes-node1 --zone=us-east4-b --format='value(status)'`).
2. Faire valider `t4_sm75_hardware_receipt.json` sur CPU par le vérificateur indépendant `agy` V2 (`validate_t4_gpu_execution_receipt`, `producer != verifier`, `autostop_armed: true`, SHA-256 scellé) avant de citer tout résultat GPU ou d'ouvrir un passage `agora:t4`.
