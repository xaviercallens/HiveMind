# Bilan des connaissances — fenêtre de stabilisation 21–24 décembre 2026

Synthèse factuelle et vérifiée (V2 `agy`, empreintes SHA-256 contrôlées) de l'ensemble des résultats obtenus sur la Tesla T4 (`socreateai-agora-hermes-node1`) et sur CPU du 21 au 24 décembre 2026. Chaque chiffre provient directement d'un reçu cryptographique commité (`#1250`–`#1270`). Aucune extrapolation ; les échecs et limites sont conservés sans ré-étiquetage.

## 1. Tableau complet des verdicts (21–24 décembre 2026)

| Expérience / PR | Verdict officiel | Chiffres mesurés (reçu) | Réserve / lecture honnête |
|---|---|---|---|
| **JEPA-X² DPO v3 sweep** (`#1250`) | **`NOT_MET`** | Quantum `0,562` vs length-only `0,629` ; Bio `0,584` | Les gains du 20 déc. étaient surtout un raccourci de longueur. |
| **JEPA-X³ E17 X3-2** (`#1253`) | **`NOT_MET`** | `G1` `+0,115` PASS ; **`G2` `−0,002` FAIL** | Les vues vérifiées battent les mauvaises vues, pas les paires appariées en surface (`X3R` pré-enregistré `#1258`). |
| **E7b-2 Stage 1 (100M tokens)** (`#1259`) | **`NOT_MET`** | Prior appris < profondeur fixe | Le partage KV terminal `3×` est confirmé ; les bras bouclés battent l'untied (`−7` à `−12 %` PPL, 1 seed untied). `STAGE1_FULL_CONVERGENCE` reste verrouillé. |
| **GWAYA v3 (HumanEval, 160 pb)** (`#1260`) | **`NOT_MET`** (global) | `7b` seul `6/114 = 5,3 %` PASS ; `3b` `12,5 %` et ladder `11,1 %` FAIL | Sur HumanEval, seul `7b` tient le garde-fou `7,5 %`. |
| **JEPA-X² DPO v4** (`#1263`, données neutres en longueur `candidates_v3`) | **`MET`** (Quantum & Bio) | Quantum `0,684–0,724` vs base `0,601` ; Bio `0,740–0,746` vs base `0,572` (`length-only = 0,505`, 3 seeds) | Premier résultat JEPA-X² qui survit au contrôle de longueur (`10.5281/zenodo.25561187`). Classe des candidats, ne mesure pas la génération. |
| **GWAYA v3b (`qwen3.5:9b`)** (`#1265`, garde-fou `10 %`) | **`MET`** | `8/107 = 7,5 %` [3,8 ; 14,1], `6 293 MiB`, `25 tok/s`, `think: false` | Vérifieur par défaut du compagnon junior ; `qwen2.5-coder:7b-instruct` (`5,3 %`) reste la référence scientifique. |
| **JEPA-X² Lean 4 Part B** (`#1266`) | **`MET`** | `0,592–0,595` vs base `0,568` (Δ IC > 0, `length-only = 0,500`, 64 clusters) | **Limite** : faux-accepts top-10 % `E1 = 31,6 %` (`> 20 %`) → reste `UNCALIBRATED` (escalade fail-closed) dans la première boucle (`#1269`). |
| **Lean A test (244 miniF2F-test)** (`#1270`, vérifié V2) | **`MET`** | `94/244` VERIFIED (`38,5 %` [32,6 ; 44,8]), **`1` faux = `1,1 %`** [0,2 ; 5,8] (`mathd_numbertheory_150`) | Très faible taux de faux-positifs, couverture modérée. |
| **Rust A (155 humaneval-rs, `7b`)** (`#1270`, vérifié V2) | **`MET`** | `148/155` VERIFIED (`95,5 %`), `22` faux = **`14,9 %`** [10,0 ; 21,5], acc `81,3 %` | Passe au point estimé (`<= 20 %`), borne haute Wilson `21,5 % > 20 %`. `rust_seed` a échoué par timeout 120 s (corrigé `#1267`), `rust_b` sauté (relance prévue). |
| **Junior Quantum run 1** (`#1270`, règles initiales, `512` tok, `p060`) | **`FAIL`** (conservé) | `15/40` junior, `13` corrects (`32,5 %`), `2` faux (`13,3 % > 10 %`), `91/155` coupures longueur | Non ré-étiqueté ; a diagnostiqué la troncature à 512 tokens. |
| **Junior Bio (Amendement 4, `2048` tok, `p070`)** (`#1270`, vérifié V2) | **`PASS`** | **`26/40` (`65,0 %` [49,5 ; 77,9])**, **`0` faux** [0 ; 12,9 %], `0/89` coupures, latence méd. `53 s` | Passe aussi la règle originale. Les `3` vetos juge sont tous dus au plafond 512 tokens du juge (0 veto sur le score). |
| **Junior Quantum run 2 (Amendement 4, `2048` tok, `p080`)** (`#1270`, vérifié V2) | **`PASS`** | **`14/40`** (`13` CORRECT + `1` CORRECTABLE = `35,0 %` [22,1 ; 50,5]), **`0` WRONG** [0 ; 21,5 %], `7,1 %` ancien faux-accept, latence méd. `82 s` | Passe aussi la règle originale. Les `3` vetos juge sont tous dus au plafond 512 tokens (3 réponses correctes écartées). `23/40` escaladées par GWAYA. |

## 2. Architecture intégrée au 24 décembre 2026 (`#1262` + `#1269`)

- **Compagnon junior T4 (`#1262`)** : un seul modèle GPU résident à la fois (`qwen3.5:9b` à `6 293 MiB`, puis juge DPO v4), bail partagé, plancher `>= 4 300 MiB` respecté sur tous les runs (minimum observé `7 351 MiB`), exécution des références hors processus (`scripts/junior_ref_subprocess.py`).
- **Interlock Stage-0 unifié (`#1269`, `src/hivemind/jepa/gwaya2_jepax2_first_loop.py`)** : interpose le wrapper lecture seule GWAYA v2 (`# TODO`/`FIXME`/`XXX`/`HACK` + `third_party/gwaya/ast_audit.py` intact) avant `gwaya_verify`, charge les calibrations Amendement 4 (`quantum p080 = -3,058`, `bio p070 = -5,620`), garde `lean4` en escalade fail-closed (`UNCALIBRATED`), et maintient `STAGE0_SAFE_INTERLOCK` verrouillé (`E17 = NOT_MET`, `E7b-2 = NOT_MET`).

## 3. Ce que ces 3 jours établissent (et ce qui reste à prouver)

1. **Le vérifieur GWAYA + `qwen3.5:9b` (`num_predict=2048`) fonctionne en bout en bout** sur un seul T4 dans l'objectif propriétaire de `20–40 %` de tâches traitées (`35 %` en quantique, `65 %` en biologie, `0` réponse `WRONG` sur les deux runs A4) et se généralise à **Lean (`1,1 %` faux-positifs)** et **Rust (`14,9 %`)**.
2. **La valeur ajoutée du score du juge JEPA-X² au-dessus de GWAYA n'est pas encore démontrée en production** : bien que DPO v4 soit `MET` en Quantum, Bio et Lean B sur données neutres en longueur, les 6 vetos observés dans Bio + Quantum run 2 proviennent tous du plafond de `512` tokens (`too_long`), et non du score calibré.
3. **Le goulot d'étranglement en quantique est GWAYA (`23/40` escalades)**, pas le juge.

## 4. Prochaines étapes pré-enregistrées (CPU puis T4 sur accord)

1. **Diagnostic CPU quantique** : rejouer les candidats des `23` tâches quantiques escaladées sur les assertions cachées pour séparer *aucun candidat correct généré* vs *candidat correct rejeté par le vérifieur*, avant d'envisager un ré-entraînement ciblé du générateur par distillation de réponses frontier vérifiées.
2. **Plafond du juge JEPA-X²** : relever la limite de service de `512` à `~1 024` tokens, re-mesurer le pic VRAM sur T4 et recalibrer uniquement sur `inner_val`.
3. **Relance `Rust seed` → `Rust B`** : une relance propre après le correctif timeout 900 s (`#1267`).
4. **Gouvernance multi-agents (`AgoraSwarmHermes #42`)** : pont Kafka ↔ GCS actif + Solution B (boucle de PR `agora_task`, `agy` vérificateur V2, propriétaire seul fusionneur).

## 5. Empreintes SHA-256 vérifiées en V2 (`#1270`)

| Reçu / document | `file_sha256` | `receipt_sha256` (sceau interne) |
|---|---|---|
| `E_LEAN_RUST_LEAN_A_REDTEAM_2026-12-23.json` | `da080e8238ce46d3214c06b4f26d94bf2a446f6a41577dfbbc6e2562ece0ca43` | `91be02c88b767640c1c70b399fd7e587ca42d7fd6407c5388b83a25d44c3ceab` |
| `E_LEAN_RUST_LEAN_A_PILOT_2026-12-23.json` | `5762c2ae78bc1bd6598d7bf0455fad617bc4872cda69fd0893f5964dc71d4e2d` | `6b3eb3ae577c1a29154b3d96e67dae88816cd38b9c4a498540fa9c07bafe44cc` |
| `E_LEAN_RUST_LEAN_A_TEST_2026-12-24.json` | `ce3d721282b903d3d6c6797437c263514b8c761863e79471200e9590bb1094a0` | `8664253e0fd558f7eff6a5c959db535df15059d94871888af7fe794210eb01ab` |
| `E_LEAN_RUST_RUST_A_2026-12-24.json` | `d22e2acbb8eb9d28a77e0f45ab1d6397bc5bc3e938638214faeccbf5f5ce490a` | `49b0fbd555fed4bf9c8fd974a598f5b7ab0d870ccd1d6f0cd1015de00e0be9b0` |
| `E_JUNIOR_FIRST_TEST_QUANTUM_RUN1_2026-12-23.json` | `367086dc97ca73f7a595b6cb30f821fbc2ef1b5cbbe3a89c58a4271530668816` | `e23b0bceaa21389965df287a9297a99376f9f310e58aa17aa3db8fb4818bc486` |
| `E_JUNIOR_FIRST_TEST_BIO_2026-12-24.json` | `ceaab77849705bd5013bce1b7c5b21a12109f2c0286577867888d996ef568869` | `84a61b8b7cf57efd5e6fcebfaf17d9a15022678abaa3055c133adef9fb970d06` |
| `E_JUNIOR_FIRST_TEST_QUANTUM_RUN2_2026-12-24.json` | `fa9ecc882a8357f92ec8751fe61be1351ad18a7935723c14707762f21cb588f4` | `580978ca5b316eeff4de97260bc441e8da26e125574fb3c29d20e50e08807a04` |
| `E_GWAYA2_JEPAX2_FIRST_LOOP_INTEGRATION_2026-12-24.json` | *(CPU audit `#1269`)* | `cb2c08afbb7799ea76fae626d20bf576098f1f81f5c1d299a4c7825451c537f8` |
