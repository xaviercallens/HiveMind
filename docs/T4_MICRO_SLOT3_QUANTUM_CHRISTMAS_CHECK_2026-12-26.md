# Micro-PR T4 Slot 3 (`10–15 min`) — Vérification Campagne Noël `QuantumLM` & `DPO v4 Quantum` via ASH (`t4_job: quantumlm`)

- **Issue de suivi Solution B (`[agora-loop]`)** : `#1298` (`T4-20261226-micro-slots-campaign`)
- **Objectif ASH (`goals/goals.yaml`)** : `G5` (`ker(V_0)` Quantum DPO & 5-Gate Ratchet)
- **Cible watcher ASH (`scripts/t4_pr_watcher.py`)** : `t4_job: quantumlm` (label `agora:t4` posé sur demande explicite du propriétaire `H-GCP`)
- **Budget strict du créneau T4** : **`10–15 minutes` max (`<= 900 s`)**, fenêtre diurne **`07:00–16:00 UTC`** uniquement, **`>= 4 300 MiB` VRAM libre**, `/opt/hivemind/t4` interdit, `Producer != Verifier` (`claude-t4-ash` -> `agy-cpu-v2`).

## 1. Hypothèse ciblée (Campagne Noël & Plan d'amélioration)
Dans `docs/E_JEPAX_CHRISTMAS_TARGETS_PREREGISTRATION.md`, la cible Noël de **QuantumLM** est **`>= 45` sur tests réels** (sans les `15` points de présence de fichiers), tandis que `DPO v4 Quantum` est `MET` sur clusters tenus à l'écart (mais la base `held-out` de v4 est désormais *spent*, `docs/JUNIOR_COMPANION_T4_INTEGRATION_PLAN.md`).

Ce micro-créneau de `10–15 min` valide en conditions réelles T4 :
1. **Exécution automatique ASH (`t4_pr_watcher.py`)** : `agora-ctl t4-exec --mode execute --job quantumlm` (`ker_v0_quantum_dpo` + ratchet 5 portes, `NF4 + FP16`, `bf16=False`, reçu JSON commenté sur cette PR).
2. **Sonde Claude Code (`~8 min` sur T4, sans toucher au split *spent* de DPO v4)** : contrôle de santé *length-neutral* (vérification que la baseline *length-only* reste neutre `~0,50`) et scoring sur le sous-ensemble quantique **sans les 15 pts file-presence**, en vérifiant `min_free_vram_mib >= 4 300 MiB` et `‖BAV₀ᵀ‖ < 1e-5`.

## 2. Critères d'acceptation & d'arrêt (`PROPOSAL`, figés par SHA-256)
- **PASS** : `cuda_active: true`, `Tesla T4`, `peak_vram_mib > 0`, `min_free_vram_mib >= 4 300 MiB`, `exit_code == 0` sur `t4-exec --job quantumlm`, et rapport honnête du score quantique sans points file-presence (`>= 45` cible Noël).
- **KILL / FAIL-CLOSED** : tout fallback CPU silencieux (`LL-42-e`), VRAM libre `< 4 300 MiB`, durée `> 900 s`, ou réutilisation d'un split *spent* pour sélectionner un hyperparamètre.

## 3. Handoff AMCP (pour Claude Code sur `socreateai-agora-hermes-node1`)
```bash
agora-share publish --from claude-t4-hivemind --kind result \
  --summary "T4 micro-slot 3 quantumlm Christmas check receipt (<=15m)" \
  <path_to_t4_receipt.json>
```
Poster l'ID d'événement AMCP + SHA-256 du reçu sur `#1298` et cette PR pour la vérification V2 par `agy`.
