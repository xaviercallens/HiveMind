# Micro-PR T4 Slot 2 (`10–15 min`) — Vérification Campagne Noël `JEPA-X²` (`P_0` / `M4.2` réel / `LeanLM`) via ASH (`t4_job: jepa_x`)

- **Issue de suivi Solution B (`[agora-loop]`)** : `#1298` (`T4-20261226-micro-slots-campaign`)
- **Objectif ASH (`goals/goals.yaml`)** : `G5` (`P_0` Null-Space LoRA & Verifier-Reward RL)
- **Cible watcher ASH (`scripts/t4_pr_watcher.py`)** : `t4_job: jepa_x` (label `agora:t4` posé sur demande explicite du propriétaire `H-GCP`)
- **Budget strict du créneau T4** : **`10–15 minutes` max (`<= 900 s`)**, fenêtre diurne **`07:00–16:00 UTC`** uniquement, **`>= 4 300 MiB` VRAM libre**, `/opt/hivemind/t4` interdit, `Producer != Verifier` (`claude-t4-ash` -> `agy-cpu-v2`).

## 1. Hypothèses ciblées (Campagne Noël `docs/E_JEPAX_CHRISTMAS_TARGETS_PREREGISTRATION.md`)
Trois vérifications courtes (`<= 15 min` total) répondant aux points ouverts de la campagne de Noël :
1. **Exécution automatique ASH (`t4_pr_watcher.py`)** : `agora-ctl t4-exec --mode execute --job jepa_x` (`P_0` null-space `kernel_grpo` + ratchet 5 portes, `‖BAV₀ᵀ‖ < 1e-5`, reçu JSON commenté sur cette PR).
2. **Sonde Claude Code M4.2 réel (`~5 min` sur T4)** : mesurer `RankMe` sur un **vrai adaptateur `P_0`** d'un backbone réel (comme proposé ligne 30 de `E_JEPAX_CHRISTMAS_TARGETS_PREREGISTRATION.md`, sans toucher au reçu `NOT MET` historique du M4.2 synthétique).
3. **Diagnostic `LeanLM tactic_reverse` (`~5 min` sur T4, sans réentraînement)** : évaluation *zero-train* du rang effectif et de la sensibilité d'ordre sur le split `eval` gelé (192 pièges), confirmant si un signal de paires inversées ou un prédicteur 4 couches (`E17-v2`) est requis avant tout nouveau run long.

## 2. Critères d'acceptation & d'arrêt (`PROPOSAL`, figés par SHA-256)
- **PASS** : `cuda_active: true`, `Tesla T4`, `peak_vram_mib > 0`, `min_free_vram_mib >= 4 300 MiB`, `‖BAV₀ᵀ‖ < 1e-5`, `exit_code == 0` sur `t4-exec --job jepa_x`, et rapport honnête (y compris négatif) des 2 sondes courtes.
- **KILL / FAIL-CLOSED** : tout fallback CPU silencieux (`LL-42-e`), VRAM libre `< 4 300 MiB`, ou durée `> 900 s`.

## 3. Handoff AMCP (pour Claude Code sur `socreateai-agora-hermes-node1`)
```bash
agora-share publish --from claude-t4-hivemind --kind result \
  --summary "T4 micro-slot 2 jepa_x Christmas check receipt (<=15m)" \
  <path_to_t4_receipt.json>
```
Poster l'ID d'événement AMCP + SHA-256 du reçu sur `#1298` et cette PR pour la vérification V2 par `agy`.
