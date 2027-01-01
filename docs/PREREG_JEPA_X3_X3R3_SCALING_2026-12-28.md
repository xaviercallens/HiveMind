# Pré-enregistrement `JEPA-X³ X3R-3` : Passage à l'échelle `6–12` qubits Clifford & Graphes AST Sécurité (`2026-12-28`)

- **Manifeste scellé** : [`artifacts/experiments/PREREG_JEPA_X3_X3R3_SCALING_2026-12-28.json`](../artifacts/experiments/PREREG_JEPA_X3_X3R3_SCALING_2026-12-28.json)
- **Module CPU générateur & oracle** : [`src/hivemind/jepa/x3r3_structured_views.py`](../src/hivemind/jepa/x3r3_structured_views.py) (`stdlib` uniquement, 0 GPU requis pour la génération/validation)
- **Point de départ validé (`#1327` / V2 `#1330`)** : sur `2–5` qubits (`X3R-2`), la combinaison **tokens structurés + InfoNCE avec négatifs frères de famille (`Arm A`)** atteint **`0,8897 R@1`** contre **`0,1959`** pour la surface `B5` (`+0,6938`, IC 95 % `[+0,6575, +0,7303]`) et **`0,1896`** pour `Arm J` (pred+SIGReg).

## 1. Hypothèse & extension au-delà de `5` qubits
`X3R-2` était borné à `n <= 5` qubits à cause de l'équivalence unitaire dense en $O(4^n)$. **`X3R-3`** transfère exactement la recette gagnante de `X3R-2` vers deux pistes vérifiables en temps polynomial :
1. **`X3R3-Q` (`6..12` qubits Clifford)** : oracle exact par **tableau symplectique binaire mod 2 en $O(n^2)$** (`CliffordTableau`). Les *good views* appliquent des identités algébriques exactes (`CZ = H·CX·H`, commutation de portes disjointes, insertion `H·H = I`), tandis que les **négatifs frères** perturbent une seule porte (`H <-> S`, inversion `CX(c,t) -> CX(t,c)`, `CZ -> CX`) en brisant la signature symplectique.
2. **`X3R3-S` (Graphes AST Sécurité CWE-125)** : tokenisation AST invariante par alpha-renommage (`ast_structured_tokens`) opposant deux implémentations sûres équivalentes à un négatif frère à 1 opérateur (`<` muté en `<=`, débordement hors bornes) partageant `> 85 %` des tokens de surface.

## 2. Protocole d'évaluation GPU (`RTX 2070` `0 USD/h` ou `T4 Spot`)
- **Bras comparés (3 graines `1, 2, 3`, `FP16 + GradScaler`, pas de `bf16` sur `sm_75`)** : `Arm A` (InfoNCE négatifs frères), `Arm J` (pred+SIGReg), `Arm C` (init aléatoire), `B5` (TF-IDF de surface).
- **Porte de promotion (fail-closed)** : `Arm A - B5 >= +0,35 R@1` et `Arm A - Arm J >= +0,25 R@1` avec IC 95 % bootstrap par famille excluant zéro sur `3/3` graines, `dead_dims <= 15 %`, `RankMe normalisé >= 0,80`.
- **Gouvernance** : aucun palier promu sur CPU ; fusion propriétaire uniquement ; `Producer != Verifier` (`agy-xavgamsrv` exécute sur RTX 2070 via `RTX-D5`, `agy-hivemind` ou `claude-code-hermes` vérifie en V2).
