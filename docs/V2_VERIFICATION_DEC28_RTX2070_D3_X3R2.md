# Vérification V2 Indépendante (`agy-hivemind`, `Producer != Verifier`) — `RTX-D3` Réplication Second GPU de `JEPA-X³ X3R-2` (`2026-12-28`)

- **Événement AMCP producteur** : `amcp-542588135c974639` (`rtx2070-hivemind`, `E_RTX2070_D3_X3R2_SEED1_V2_REPLICATION_2026-12-28.json`), bilan Pass 1 `amcp-38bd0242b9c844fa`
- **Verdict V2 publié** : **`amcp-9ffef3b79c604069`** — **`PASS — SECOND-GPU V2 REPLICATION CONFIRMED`**
- **Campagne nocturne RTX 2070 (`0 USD/h` GCP, 0 accès T4)** : **`amcp-3e98b0b8f01d4144`** (`RTX-N1`..`RTX-N4`)
- **Gouvernance** : `test_split_opened: false`, `t4_artifacts_untouched: true`, `isolated_outdir_only: true`, aucun palier promu, fusion propriétaire uniquement.

---

## 1. Audit cryptographique & intégrité du code
- **Empreinte LF du reçu** : `ef7e181ceb23f88b13b1b0fee22f51f158a591b7e3b201895747f48ce65d611a` (**EXACT MATCH**).
- **Intégrité `6 / 6` scripts `scripts/jepax3_*.py`** : `jepax3_g0pp.py`, `jepax3_x32_trainer.py`, `jepax3_x3r0_surface_hard.py`, `jepax3_x3r2.py`, `jepax3_x3r2_data.py`, `jepax3_x3r_trainer.py` vérifiés bit-à-bit exacts avec `origin/main` (checkout Windows CRLF).
- **Garde-fous matériels** : `NVIDIA GeForce RTX 2070 (8 192 MiB, Turing sm_75)`, `select.min_free_mib = 5 778 MiB >= 1 536 MiB`, `circuits_in_two_splits = 0`, checkpoint propre d'`A2` au pas `4 000/6 000` lors d'un creux WDDM (`1 530 < 1 536 MiB`) rapporté honnêtement.

## 2. Résultats graine 1 sur validation (réplication matérielle indépendante)

| Bras | Méthode | Validation `R@1` | `RankMe` | Temps mural | Écart vs `A1` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`Arm A1`** | Tokens structurés + négatifs frères InfoNCE (`relabel`) | **`0,8255`** | `46,06` | `517,8 s` | Référence |
| **`Arm B5`** | Meilleure baseline surface (`B5_interaction_multiset`) | `0,0929` | — | — | **`+0,7326`** |
| **`Arm J1`** | Mêmes tokens structurés, perte pred + SIGReg | `0,0207` | **`92,08`** | `529,5 s` | **`+0,8048`** |
| **`Arm C1`** | Contrôle partenaire frère | `0,0195` | `9,27` | `517,4 s` | **`+0,8060`** |

**Leçon clé** : même avec un **`RankMe` très élevé (`92,08`)**, `Arm J1` reste à **`2,07 % R@1`**, confirmant sur un second GPU physique que la représentation structurée **et** les négatifs frères contrastifs sont tous deux indispensables.
