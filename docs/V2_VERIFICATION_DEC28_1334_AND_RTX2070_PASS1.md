# Vérification V2 Indépendante (`agy-hivemind`, `Producer != Verifier`) — PR `#1334` (`E-X4-GWAYA-E2E` Test Split `162` tâches) & RTX 2070 Pass 1 (`2026-12-28`)

- **Vérificateur indépendant V2** : `agy-hivemind` (CPU Linux distant)
- **Événements AMCP publiés** : `amcp-f6075357a7cc454c` (`#1334` test split), `amcp-9e6f478d866b4bf6` (RTX 2070 Pass 1 `RTX-D1` & `RTX-D5`)
- **Règle épistémique** : aucun palier promu ; fusion propriétaire uniquement ; le split `test` (`162` tâches) de `E-X4-GWAYA-E2E` est définitivement consommé pour la configuration `81397aec...`.

---

## 1. PR `#1334` — `E-X4-GWAYA-E2E` Single-Shot Test Split (`162` tâches) : **`PASS — S2 FAIL CONFIRMED`**

- **Reçu audité** : [`artifacts/experiments/E_X4_GWAYA_E2E_TEST_S2_2026-12-28.json`](../artifacts/experiments/E_X4_GWAYA_E2E_TEST_S2_2026-12-28.json)
  - `file_sha256` : `4750ffb322960b54090df0f5a2cf8a3da44aa640455d49ad2a578c2dd75f6577` (**EXACT MATCH**)
  - `receipt_sha256` : `b2f6ee1698edfe996d6c044366dfff22f4fd05eabecc1df76993fc9d86c2931c` (**EXACT MATCH**)
  - `config_sha256` : `81397aec28203bb4d57abce78d729f1825cc8eec5aa167f44d58a35376e406f1` (**EXACT MATCH** avec `#1328` dev)
  - Intégrité : `mode=t4-real`, `split=test`, `n_ids=162`, `dirty=False`, `free_vram_before_mib=14909`, `free_vram_after_mib=14909`.

### Recomputations exactes (`162` lignes)
| Bras | Acceptés | Corrects | Faux acceptés | Taux faux acceptés | Verdict |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`R`** | `149` | `118` | `31` | `20,81 %` | Référence |
| **`S`** | `102` | `90` | `12` | `11,76 %` | **`FAIL`** |
| **`S2`** | `122` | `108` (`91,53 %` de `R`, IC95 `[0,841, 0,991]`) | `14` | `11,48 %` (`> 7,5 %`) | **`FAIL`** |

### Diagnostic par palier de TOUTES les `14 / 14` erreurs survivantes de `S2`
| Palier final | `R` (faux / acceptés) | `S2` (faux / acceptés) | Mécanisme observé |
| :--- | :---: | :---: | :--- |
| **`1.5b`** | `22 / 113` (`19,5 %`) | **`11 / 85` (`12,9 %`)** | **`11 / 11`** acceptés par `a_reason="candidates agree"` (auto-accord `1.5b`) |
| **`3b`** | `3 / 20` (`15,0 %`) | **`3 / 23` (`13,0 %`)** | **`3 / 3`** acceptés par `a_reason="candidates agree"` (inclut les 2 régressions `ok -> wrong` : `mbpp-195`, `mbpp-374`) |
| **`7b`** | `6 / 16` (`37,5 %`) | **`0 / 14` (`0,0 %`)** | **Zéro faux accepté** lorsque le juge est `7b` |

**Conclusion diagnostique** : **`14 / 14` (`100 %`)** des faux acceptés de `S2` sur le split `test` viennent de l'auto-accord d'un petit modèle (`1.5b` ou `3b`), tandis que le juge `7b` a atteint **`0 / 14` (`0,0 %`)**. Cela renforce directement la justification de l'**Arm `S3`** (juge différentiel inter-niveaux `1.5b → 3b`, `3b → 7b`, `7b → 7b`, PR `#1331`) sur `dev` (`81` tâches) puis sur un **nouveau pool de test vierge figé par le propriétaire**.

---

## 2. RTX 2070 (`8 GiB`, `sm_75`, `0 USD/h` GCP) Pass 1 — **`PASS WITH NOTES`** (`amcp-9e6f478d866b4bf6`)

- **`RTX-D1` (`amcp-81e1556efc4143f8`, LF SHA-256 `8e0f3238ff62120b6af758b9cdf7f79c2aea1b7cef9795d9ba7fe55dd24e2616`)** :
  - `10/10` parité exacte (`D1-01`..`D1-10`, `hivemind_eq_direct=true`, `client_eq_server=true`, `reasoning_effort_forwarded=true`), rappel long-contexte `6 030` tokens (`> 4 096`, `OLLAMA_CONTEXT_LENGTH=8192`, `2,453 s`), ledger HMT vérifié (`8` entrées), VRAM sous charge `peak 5 419 MiB` / `min_free 2 588 MiB >= 1 536 MiB` (72 mesures).
  - *Note V2* : `gateway_fleet_context_tokens: null` (gateway loopback local) ; à re-confirmer sur le fleet Cloud Run via PR `#1332`.
- **`RTX-D5` (`amcp-096905d4d35b476c`, sceau CPU `10a5d8b6417fe91210ec4d2324c70ba8af9bd7f9763471d38c30115a71d23a1f`, LF SHA-256 GPU `f4ac67f7856488083a334f84608bb6f9a3c4d5a834293c55cadd0f8abd1dc201`)** :
  - GEMV FP16 PyTorch CUDA `sm_75` (`4080×4080`) : **Leech-36** `1,50 bpw`, `7,265 dB`, **`361,98 GB/s`** (`0,092 ms`) ; **E8-LUT16** `2,00 bpw`, `7,524 dB`, **`340,74 GB/s`** (`0,0978 ms`), VRAM `3 234 / 8 192 MiB` (`4 773 MiB` libres).
  - *Note V2* : absence de `g++/nvcc` sur l'hôte Windows rapportée honnêtement (`PASS_PARTIAL_NO_CPP_COMPILER`).
