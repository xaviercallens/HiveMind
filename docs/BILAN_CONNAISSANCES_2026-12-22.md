# Bilan du 20 au 22 décembre 2026 : résultats, lecture, connaissances acquises, améliorations

Statut : **synthèse**. Chaque chiffre vient d'un reçu ou d'un document du dépôt (colonne « Source »). Les verdicts officiels ne sont
pas modifiés. La section 4 contient des **propositions**, pas des pré-inscriptions. Dates en UTC.

Objectif rappelé par le propriétaire le 22 décembre : un modèle **à poids ouverts** qui fait le développement et les tâches simples
sous le vérificateur GWAYA, avec un modèle frontier au-dessus de lui en maître (approche maître et élève) pour le reste.

## 1. Résultats

AUROC : 0,50 = hasard, 1,0 = parfait. « Longueur seule » = le score obtenu en préférant simplement la réponse la plus longue (ou la plus
courte) ; c'est le raccourci le plus simple, et un modèle doit le battre. Faux VERIFIED = part des réponses validées par GWAYA qui
échouent aux tests cachés.

| Expérience | Date | Verdict officiel | Chiffres clés | Signal positif | Source |
|---|---|---|---|---|---|
| JEPA-X² DPO v1 (juges, avec prompts) | 20 déc. | MET, un seed | quantique 0,729 contre 0,518 ; rust 0,860 contre 0,719 ; bio 0,726 contre 0,492 | aucun confirmé : non répliqué | `docs/JEPA_X2_QUANTUM_DPO_PROMPTED_T4_2026-12-20.md` |
| JEPA-X² DPO v2 (données équilibrées en longueur) | 21 déc. | NOT_MET | quantique +0,107 [0,019 ; 0,198] sur la base, mais sous la longueur seule (0,631) ; bio +0,006 | à longueur égale : +0,071 et +0,046 | `docs/JEPA_X2_DPO_V2_REPLICATION_2026-12-21.md` |
| JEPA-X² DPO v3 (8 réglages, sélection sur validation interne, 3 seeds) | 22 déc. | NOT_MET (quantique et bio) | quantique 0,562 contre 0,517 (+0,045 [0,008 ; 0,083]), sous la longueur seule 0,629 (−0,067 [−0,135 ; −0,016]) ; bio 0,584 contre 0,499 (+0,085 [0,013 ; 0,160]), longueur seule 0,501 (+0,083 [−0,027 ; 0,182]) | à longueur égale : +0,065 [0,028 ; 0,102] et +0,099 [0,051 ; 0,155] | `docs/JEPA_X2_DPO_V3_RESULTS_2026-12-22.md` |
| GWAYA, confirmation v1 (398 problèmes) | 20 déc. | NOT MET | 1.5b : 8,3 % de faux VERIFIED (limite 7,5 %) ; 7b : −3 points de réussite | le 3b passe ; les tests de propriétés (B) n'apportent rien | `docs/GWH12_VERIFIER_CONFIRMATION_RESULT_2026-12-20.md` |
| GWAYA, confirmation v2 (241 problèmes neufs) | 21 déc. | INCONCLUSIVE (1.5b : 99 VERIFIED pour un plancher de 100) | faux VERIFIED : 1.5b 5,1 %, 3b 5,2 %, 7b 4,2 % ; avec le seul test visible : 18,3 / 14,1 / 8,9 % | le test différentiel divise les faux VERIFIED par 2 à 3 ; 3b et 7b passent leurs garde-fous | `docs/E7B1_AND_GWAYA_V2_RESULTS_2026-12-21.md` |
| E7b-1 (modèle en boucle 120M, 33,3M tokens) | 21 déc. | NOT_MET | modèle en boucle moins bon que le modèle ordinaire de même mémoire (log-PPL +0,071 [0,067 ; 0,075]) et 2,5 fois plus lent ; le prior appris n'aide pas | cache KV 3,0 fois plus petit (100,7 → 33,6 Mo à 2 048 de contexte), sans perte de perplexité | même document |
| JEPA-X³, portes G0 → G0′ → G0″ | 20-21 déc. | G0 impossible à passer (prouvé en Lean) ; G0′ passe mais quasi trivial ; **G0″ passe, de justesse** | R@1 : TF-IDF 0,104 ; multiensemble de portes 0,680 pour une limite de 0,70 ; type de rendu 0,037 pour 0,10 | l'instrument sépare la qualité des vues de la surface | `artifacts/experiments/E_JEPAX3_GOODVIEWS_G0PP_2026-12-21.json`, PR #1244 |
| Autonomie open-weight seule | avant le 21 déc. | faible | utilité 0,4 contre 1,6 pour la référence (n = 5, notée par la référence) | aucun | `docs/PLAN_2026-12-21.md` |
| Corpus Lean | 20 déc. | pas un résultat de modèle | 2,33 M de paires sans `sorry` | corpus prêt | PR #1234 |

Sans résultat à cette date : baseline X3-0 (relancée le 22 à 07:27 après un échec de lancement), X3-2, E7b-2 (pré-enregistré, 120M,
100M tokens), mesure de capacité des Qwen 14B et 27B sur la T4.

## 2. Lecture, brique par brique

**GWAYA (vérificateur) : la brique la plus solide.** Faire écrire deux réponses indépendantes et les confronter sur des entrées
générées (test différentiel) ramène les faux VERIFIED vers 4 à 5 % avec un modèle 3B ou 7B. Le verdict officiel reste INCONCLUSIVE
à cause du plus petit modèle (1.5b), qui a manqué l'effectif minimal d'une unité. « VERIFIED » ne veut pas dire « correct » : il reste
environ une réponse fausse sur vingt.

**JEPA-X² (juges) : un signal réel, petit, pas encore utilisable.** Trois essais de suite racontent la même histoire. Les grands gains du
20 décembre venaient surtout de la longueur des réponses. Une fois la longueur neutralisée, il reste +0,05 à +0,10 d'AUROC, avec un
intervalle de confiance qui exclut zéro dans les deux domaines (v2 et v3). En quantique, le juge reste en dessous de la règle « prendre
la plus longue ». En bio, il la dépasse dans le même sens sur les trois seeds, mais l'intervalle touche zéro.

**JEPA-X³ (bonnes vues) : l'instrument est prêt, la marge est étroite.** Compter les portes d'un circuit retrouve déjà la bonne classe
68 fois sur 100. Un modèle appris doit donc battre 0,68, pas le hasard. X3-2 dira s'il y arrive.

**E7b (modèle en boucle) : un gain de mémoire, pas de gain de qualité.** Le partage du cache en fin de boucle divise la mémoire par 3 sans
coût. Mais ce gain existe aussi sans l'idée nouvelle (le prior de profondeur appris), et un modèle ordinaire de même mémoire fait mieux.
E7b-2 teste si le prior aide à l'échelle prévue (100M tokens).

**JEPA-X⁴ (chef d'orchestre) : inchangé, Stage 0.** Il reste sûr parce que c'est le vérificateur qui décide, pas le routeur.

## 3. Ce que nous avons appris

### Sur les modèles
1. **Le vérificateur compte plus que le juge appris.** Le gain mesurable aujourd'hui vient du contrôle par exécution (GWAYA), pas d'un
   modèle qui note les réponses.
2. **La taille aide le vérificateur.** Du 1.5b au 7b, la couverture passe de 41 % à 69 % et les faux VERIFIED de 5,1 % à 4,2 %. Le 1.5b
   ajoute 4 réponses validées pour 16 % de GPU en plus : il ne vaut pas sa place (lecture faite après coup, à confirmer).
3. **Un juge appris retient d'abord les raccourcis.** La longueur expliquait l'essentiel du premier « succès ». Le vrai signal est d'un
   ordre de grandeur plus petit.
4. **Le prior de profondeur appris n'a pas montré d'avantage** à 33M tokens (deux seeds favorables, un contraire). La mémoire, elle, est
   acquise.
5. **Un modèle ouvert seul n'est pas autonome** (0,4 contre 1,6). Cela confirme le schéma maître et élève : le modèle ouvert traite le
   simple sous contrôle, le modèle frontier garde le reste.

### Sur la méthode
6. **Toute porte doit inclure le raccourci le plus simple.** Sans la référence « longueur seule », le résultat du 20 décembre serait
   encore présenté comme un succès.
7. **Le raccourci peut être dans les données de test.** En quantique, la longueur seule vaut 0,629 sur le jeu de test (« plus long =
   valide ») et 0,534 dans l'autre sens sur les données d'entraînement. Le biais vient de la construction du jeu de test. La suite
   passe donc par de meilleures données, pas par un nouveau balayage.
8. **Une petite validation interne flatte le modèle.** Les réglages retenus valaient 0,810 et 0,727 en validation interne, contre 0,562
   et 0,584 sur des groupes jamais vus. Avec 20 et 35 exemples positifs, cette validation ne pouvait pas départager 8 réglages. La
   pré-inscription l'avait annoncé.
9. **Une porte se vérifie avant d'être enregistrée** : G0 ne pouvait être passée par aucun graphe, G0′ était presque automatique. Il faut
   tester qu'une porte peut échouer et peut réussir.
10. **Un plancher d'effectif mal dimensionné rend un verdict inutilisable.** La confirmation v2 est INCONCLUSIVE pour une unité manquante
    sur un étage qu'on abandonne de toute façon. Le calcul de puissance se fait avant de fixer le plancher.
11. **Des seuils trop hauts transforment chaque essai en échec.** Consigne du propriétaire (22 décembre) : pour des modèles ouverts, un
    niveau de 4 à 5 % est déjà un bon résultat ; les prochains seuils seront modestes, et le gain se juge sur l'ensemble du système.

### Sur l'exploitation du GPU
12. **Un plantage est un arrêt, pas un verdict.** Aucun des incidents ci-dessous n'a changé un verdict, mais chacun a coûté du temps.

| Incident | Cause | Correctif |
|---|---|---|
| E7b-1 : mémoire insuffisante au pas 1 | micro-lot de 8 | micro-lot 4 × accumulation 8 (même nombre de tokens par pas) |
| E7b-1 : reprise impossible sur GPU | état du générateur aléatoire rechargé sur le mauvais appareil | corrigé, PR #1244 |
| File de nuit bloquée 54 min (20 déc.) | verrou GPU pris deux fois | corrigé, AgoraSwarmHermes #33 |
| Baseline X3-0 arrêtée après 2 min (22 déc.) | `hivemind.config.ensure_local_drive_caches()` redirige le cache Hugging Face vers `<dépôt>/.cache` ; dans une copie figée ce cache est vide, et le lanceur interdisait le réseau | `HF_DATASETS_CACHE` fixé dans le lanceur ; relance unique à 07:27 |

Règle retenue : avant tout run long depuis une copie figée du dépôt, rejouer la phase de chargement hors GPU avec le même environnement.

## 4. Améliorations proposées (à pré-enregistrer avant tout run)

Seuils modestes, conformément à la consigne du 22 décembre. Les contrôles honnêtes restent : référence « longueur seule », intervalles
de confiance, données jamais vues, aucune modification après le lancement. Les verdicts déjà rendus ne sont pas requalifiés.

| Brique | Amélioration | Seuil proposé |
|---|---|---|
| Système complet (`docs/E_X4_GWAYA_E2E_PREREGISTRATION.md`) | devient la mesure principale : part des problèmes résolus et validés à juste titre, faux VERIFIED, part conservée par le juge | faux VERIFIED ≤ 7,5 %, au moins 100 VERIFIED, part conservée ≥ 0,80 : ce sont les seuils déjà proposés dans ce document ; proposition : pour le choix laissé ouvert entre 7,5 % et 5,5 %, garder 7,5 % |
| GWAYA, confirmation v3 | nouveau jeu de problèmes (MBPP est épuisé) ; échelle sans le 1.5b : 3b → 7b, 7b seul, ou 7b → 14b ; test différentiel partout | faux VERIFIED ≤ 7,5 % par configuration ; plancher d'effectif calculé à l'avance |
| Modèle plus grand | `qwen2.5-coder:14b` et `qwen3.8:27b` (Apache 2.0) : mesurer mémoire et vitesse sur la T4, puis essai sur un jeu de développement | critère : couverture meilleure à faux VERIFIED non supérieurs |
| JEPA-X² (juges) | nouvelles données de test et d'entraînement où la longueur seule reste entre 0,45 et 0,55 ; au moins 48 groupes de test ; validation interne plus grande | gain ≥ +0,03 d'AUROC sur la meilleure référence simple, intervalle excluant 0, même signe sur 3 seeds |
| JEPA-X³ | lire X3-2 contre la référence « multiensemble de portes » (0,68), pas contre le hasard | celui de la pré-inscription, inchangé |
| E7b | lire E7b-2 ; quel que soit le verdict, garder le partage du cache comme option de mémoire | celui de la pré-inscription (δ = 0,02), inchangé |
| Exploitation | essai de chargement hors GPU avant chaque run long ; test du verrou imbriqué | aucun échec de lancement |

### Qwen 3.8 et Qwen 4 sur la T4 (relevé du 22 décembre)
- `qwen4:35b-a3b` : 37 Go, même en `q4_K_M`. C'est plus que la mémoire de la machine (29 Go de RAM, environ 10 Go de carte utilisables
  sous le plancher de 4 300 MiB). **Ne tient pas.**
- `qwen3.8:27b` : 17 Go, 27,3 milliards de paramètres, Q4_K_M, Apache 2.0, contexte 262 144. Téléchargé. Ne tient pas en entier sur la
  carte : une partie des couches doit tourner sur le processeur. Mesure de mémoire et de vitesse programmée ; **non mesuré à cette date**.
- `qwen2.5-coder:14b` : 9,0 Go, téléchargé ; estimation : tient juste au-dessus du plancher ; **non mesuré à cette date**.

## 5. En cours

| Étape | État le 22 décembre au matin |
|---|---|
| Baseline X3-0 | en cours depuis 07:27, arrêt forcé à 16:30 |
| X3-2 | autorisé par le propriétaire ; part seul si le reçu X3-0 existe et si G0″ est intact ; arrêt forcé à 23:00 |
| Mesure Qwen 14B et 27B | après X3-2, 45 min au plus |
| E7b-2, étape 1 | après la mesure ; environ 13 h ; troisième seed seulement si les deux premiers passent |

HiveMind reste gelé (fichier HOLD, crons en pause) jusqu'au « go » du propriétaire. Rien n'est publié sur Zenodo.
