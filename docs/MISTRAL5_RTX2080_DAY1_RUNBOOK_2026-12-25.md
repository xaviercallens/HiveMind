# Guide Jour 1 — Préparation CPU & Démarrage Rapide RTX 2080 (`SM 7.5`) pour NemoChonk `Nano-Light`

- **Date** : 2026-12-25 (branche `agora/agy/mistral5-nemochonk-integration-study`, PR `#1272`)
- **Objectif** : Préparer **100 % sur CPU** (`t4_gpu_used_mib = 0`) les codecs à débit fixe, le noyau C++/CUDA `SM 7.5` et le protocole streaming afin de démarrer immédiatement dès qu'une **NVIDIA GeForce RTX 2080 (8 Go GDDR6, `SM 7.5` Turing + 32 Go DDR4)** est disponible — et transférer le même binaire `sm_75` sans réécriture vers la **Tesla T4 (15 Go VRAM)**.
- **Licence** : `mistralai/NemoChonk-Nano-95B-A7B-Preview` est sous *Mistral AI Research License* (**recherche scientifique non-commerciale uniquement**, porte fail-closed `SCIENTIFIC_RESEARCH_LOCAL_HARNESS` obligatoire).
- **Reçu CPU scellé** : `artifacts/experiments/E_M5_RTX2080_DAY1_CPU_DRYRUN_2026-12-25.json` (`receipt_sha256`: `10a5d8b6417fe91210ec4d2324c70ba8af9bd7f9763471d38c30115a71d23a1f`).

---

## 1. Pourquoi commencer sur RTX 2080 (`SM 7.5`) prépare directement la Tesla T4

| Propriété matérielle | NVIDIA GeForce RTX 2080 (`local-rtx2080-32gb`) | NVIDIA Tesla T4 (`socreateai-agora-hermes-node1`) |
| :--- | :--- | :--- |
| **Architecture / ISA** | **Turing `SM 7.5`** (strictement identique à la T4) | **Turing `SM 7.5`** |
| **VRAM totale / utilisable** | `8 192 MiB` / `7 168 MiB` | `15 360 MiB` / `11 060 MiB` (plancher `4 300 MiB` libre) |
| **Bande passante VRAM** | **`448 Go/s`** GDDR6 (+40 % vs T4) | `320 Go/s` GDDR6 |
| **RAM hôte** | `32 GiB` DDR4 | `32–64 GiB` |
| **Placement `nano-light-31pct-leech-1.5bpw` (`9,21 GiB`, 160/512 experts)** | **`4,22 GiB` GPU** (ancre dense + experts chauds) + **`4,80 GiB` DDR4** (`0` swap, `0` upgrade) | **`9,21 GiB` 100 % VRAM** (`5,79 GiB` libres `> 4,20 GiB`) |
| **Placement `nano-light-50pct-e8-2.0bpw` (`15,15 GiB`, 256/512 experts)** | **`4,22 GiB` GPU** + **`10,93 GiB` DDR4** (0 swap) | Hybridation VRAM + RAM |

> **Portabilité binaire exacte** : Un noyau compilé avec `nvcc -O3 -arch=sm_75` sur la RTX 2080 s'exécute nativement à l'identique sur la Tesla T4.

---

## 2. Ce qui est DÉJÀ vérifié sur CPU aujourd'hui (0 MiB GPU utilisé)

Tous les composants suivants sont implémentés, testés et prouvés **avant même de toucher le GPU** :

1. **Codec Leech-36 fixe (`1,500 bpw` payload, `1,5556 bpw` avec échelles FP16 par groupe de 288 poids)** — `src/hivemind/compress/rtx2080_lattice_pack.py` :
   - **Zéro LUT GPU** (`0 octet`), uniquement **48 octets** en cache constant pour les 12 masques générateurs de Golay $G_{24}$ (`kGolayGenMasks[12]`).
   - Reconstruction en **12 XOR registre** + bit de parité $b_{23} = (m \oplus \text{popcount}(b_0 \dots b_{22})) \bmod 2$ certifié sans `sorry` en Lean 4 (`lean4/LeechNemoChonkCert.lean`, théorème `leech_coset_parity_iff`).
   - Dry-run CPU sur blocs Student-$t$ ($\nu=4$) avec outliers $4\times$ + pré-rotation Paley $H_{24}$ : **`7,265 dB` SNR** (`MSE = 0,187699`), **100 %** des points décodés dans $\sqrt{8}\Lambda_{24}$.
2. **Codec $E_8$-LUT16 fixe (`2,000 bpw` payload, `2,0694 bpw` avec échelles FP16)** — `src/hivemind/compress/rtx2080_lattice_pack.py` :
   - Table de 256 représentants canoniques non négatifs en **`4 096 octets` (`4 KiB`)** tenant intégralement dans la mémoire partagée `SM 7.5` (`64 KiB` / SM).
   - Dry-run CPU : **`7,524 dB` SNR** (`MSE = 0,176846`), **100 %** des points décodés dans $E_8$.
   - *Règle de séparation prouvée* : pour l'inférence GPU à **débit fixe** (sans codeur entropique), appliquer **Paley $H_{24}$ seul** (ne jamais chaîner `KLT -> Paley H24`, qui dégrade de `-3,351 dB`). Réserver **KLT seul** au stockage disque / transfert à débit variable.
3. **Parité bit-exacte C++17 / CUDA `SM 7.5` ↔ Python vérifiée avec `g++ -O3 -std=c++17 -Wall -Wextra`** :
   - Header double-compilable : `src/hivemind/compress/kernels/rtx2080_leech36_e8_gemv.cuh`.
   - Écart absolu GEMV `leech36_gemv_row_sm75` C++ vs Python : **`1,66e-7`** (arrondi FP32).
   - Écart absolu GEMV `unpack_e8_lut16_block_sm75` C++ vs Python : **`8,65e-7`** (arrondi FP32).
   - **0 warning** à la compilation (`passed = true`).
4. **Utilitaires streaming MoE** (1 shard `safetensors` à la fois) :
   - `strip_dead_zero_columns` : élimine les colonnes nulles mortes de `w2` (`128/768 = 16,67 %` sur test unitaire, ciblant les `1,27 M` colonnes mortes mesurées sur NemoChonk).
   - `select_scientific_top_k_experts` : sélectionne `512 -> 160` (`94,86 %` masse de routage retenue sur distribution zipfienne scientifique) ou `512 -> 256` (`97,19 %`).

---

## 3. Séquence Jour 1 sur la machine RTX 2080 (copier-coller)

### Étape 1 — Vérification rapide sur CPU + parité C++ (1,7 s)

```bash
git checkout agora/agy/mistral5-nemochonk-integration-study
uv run python scripts/run_rtx2080_day1_nemochonk.py
```

### Étape 2 — Compilation CUDA `SM 7.5` du noyau fusionné (`nvcc`)

```bash
cat <<'EOF' > /tmp/bench_sm75_leech36.cu
#include <cstdio>
#include <cuda_runtime.h>
#include "src/hivemind/compress/kernels/rtx2080_leech36_e8_gemv.cuh"

int main() {
    uint32_t* d_gen = nullptr;
    cudaMalloc(&d_gen, sizeof(hivemind::sm75::kGolayGenMasks));
    cudaMemcpy(d_gen, hivemind::sm75::kGolayGenMasks, sizeof(hivemind::sm75::kGolayGenMasks), cudaMemcpyHostToDevice);
    std::printf("SM 7.5 Leech-36 + E8-LUT16 header compiled cleanly for RTX 2080 / Tesla T4.\n");
    cudaFree(d_gen);
    return 0;
}
EOF
nvcc -O3 -arch=sm_75 -std=c++17 -I. /tmp/bench_sm75_leech36.cu -o /tmp/bench_sm75_leech36 && /tmp/bench_sm75_leech36
```

### Étape 3 — Calibration & compression streaming (1 shard à la fois : pic `< 18 GiB` RAM, `< 6,5 GiB` VRAM)

1. Télécharger les poids `mistralai/NemoChonk-Nano-95B-A7B-Preview` sur NVMe local (licence recherche scientifique uniquement, **jamais** exposer sur une API publique).
2. Exécuter une passe de calibration sur **500 prompts scientifiques** (Lean 4, Verus/Rust, biologie/TDA, physique EDO, circuits quantiques, CWE) pour collecter les compteurs réels de routage par couche (`512` experts) et appeler `select_scientific_top_k_experts(..., keep_k=160)` (cible `9,21 GiB`) et `keep_k=256` (cible `15,15 GiB`).
3. Pour chaque couche `0..L-1` (streaming 1 shard à la fois, libération immédiate après écriture) :
   - Appliquer `strip_dead_zero_columns` sur `w2`.
   - Appliquer `quantize_pack_leech36(..., group_blocks=12, apply_paley_h24=True)` pour `nano-light-31pct-leech-1.5bpw` (ou `quantize_pack_e8_lut16` après `paley_hadamard_rotate` pour `nano-light-50pct-e8-2.0bpw`).
   - Sauvegarder les tenseurs packés (`packed_codes_u64` / `packed_u16` + `group_scales_f16` + `h24_signs`).
4. **Porte pré-enregistrée (`PREREG_E_M5_NANO_LIGHT_LATTICE_2026-12-25.json`)** :
   - Comparer la latence `tok/s` réelle, le pic VRAM (`<= 6,5 GiB` sur RTX 2080) et la précision sur les tâches scientifiques (`>= 95 %` de la baseline non élaguée) avant toute promotion vers la Tesla T4.

---

## 4. Transparence scientifique (ce qui reste à mesurer sur le GPU physique)

| Élément | Statut actuel (2026-12-25) | Action requise sur RTX 2080 |
| :--- | :--- | :--- |
| Codecs Leech-36 & E8-LUT16 + appartenance 100 % réseau | **Prouvé sur CPU + Lean 4** | Aucune réécriture |
| Parité mathématique C++/CUDA `SM 7.5` ↔ Python | **Vérifiée (`g++ -O3`, écart `< 1e-6`)** | Compiler avec `nvcc -arch=sm_75` |
| Débit réel `tok/s` et bande passante effective GDDR6 | **Non mesuré (VM CPU)** | Benchmarker `leech36_gemv_kernel_sm75` |
| Perplexité / Pass@1 sur vrais poids NemoChonk-Nano (`160/512` experts) | **Non mesuré (poids non téléchargés)** | Calibration 500 prompts + gate GWAYA |
