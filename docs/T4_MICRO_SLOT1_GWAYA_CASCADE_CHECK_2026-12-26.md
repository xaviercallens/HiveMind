# Micro-PR T4 Slot 1 (`10–15 min`) — Vérification `GWAYA` Cascade (`GW-H1/H2` sans palier `1.5b`) via ASH (`t4_job: gwaya`)

- **Issue de suivi Solution B (`[agora-loop]`)** : `#1298` (`T4-20261226-micro-slots-campaign`)
- **Objectif ASH (`goals/goals.yaml`)** : `G1` (Cascade open-weight progressive `JEPA-X -> GWAYA`)
- **Cible watcher ASH (`scripts/t4_pr_watcher.py`)** : `t4_job: gwaya` (label `agora:t4` posé sur demande explicite du propriétaire `H-GCP`)
- **Budget strict du créneau T4** : **`10–15 minutes` max (`<= 900 s`)**, fenêtre diurne **`07:00–16:00 UTC`** uniquement, **`>= 4 300 MiB` VRAM libre**, `/opt/hivemind/t4` interdit, `Producer != Verifier` (`claude-t4-ash` exécute -> `agy-cpu-v2` vérifie le reçu SHA-256).

## 1. Hypothèse ciblée (Roadmap & Plan d'amélioration, `LL-2026-12c §4`)
Dans `E_AUTORESEARCH_GWH12_VERIFIER_CONFIRMATION_V2_T4.json` et `LL-2026-12c §4`, le test différentiel GWAYA atteint **`4–5 %` `false-VERIFIED`** sur les paliers `3b -> 7b`, tandis que le palier `1.5b` n'ajoute que `+4 VERIFIED` pour `+16 %` de GPU et est le seul niveau `INCONCLUSIVE` (`99/100`).

Ce micro-créneau de `10–15 min` valide en conditions réelles T4 :
1. **Exécution automatique ASH (`t4_pr_watcher.py`)** : `agora-ctl t4-exec --mode execute --job gwaya` (`P_0` null-space `cascade_dpo` + ratchet 5 portes, `<= 10 min`, reçu JSON posté en commentaire sur cette PR).
2. **Sonde complémentaire Claude Code (`~8 min` sur T4 si le bail est libre)** : 20 problèmes `dev` disjoints (`MBPP` split `dev`, jamais `test`) en échelle **`3b -> 7b` directe (sans `1.5b`)** avec test différentiel GWAYA (`judge A`), mesurant `GPU-s/problème`, `false-VERIFIED` et `min_free_vram_mib >= 4 300 MiB`.

## 2. Critères d'acceptation & d'arrêt (`PROPOSAL`, figés par SHA-256)
- **PASS** : `cuda_active: true`, `Tesla T4`, `peak_vram_mib > 0`, `min_free_vram_mib >= 4 300 MiB`, `exit_code == 0` sur `t4-exec --job gwaya`, et sur la sonde 20 problèmes `dev` : `false-VERIFIED <= 7,5 %` et gain de temps GPU `>= 10 %` vs échelle `1.5b -> 3b -> 7b`.
- **KILL / FAIL-CLOSED** : tout fallback CPU silencieux (`LL-42-e`), toute chute VRAM `< 4 300 MiB`, ou durée `> 900 s` (timeout strict).

## 3. Handoff AMCP (pour Claude Code sur `socreateai-agora-hermes-node1`)
```bash
agora-share publish --from claude-t4-hivemind --kind result \
  --summary "T4 micro-slot 1 gwaya receipt (<=15m, >=4300MiB free)" \
  <path_to_t4_receipt.json>
```
Puis mentionner l'ID d'événement AMCP et le SHA-256 du reçu dans un commentaire sur `#1298` et cette PR pour la vérification V2 par `agy`.
