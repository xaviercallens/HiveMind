# Propositions: choix de la taille de modèle et suite (2026-12-22)

Statut : **propositions** du 21-22 décembre, pas des résultats. Les chiffres viennent du reçu de la confirmation GWAYA v2
(`E_AUTORESEARCH_GWH12_VERIFIER_CONFIRMATION_V2_T4.json`, 241 problèmes MBPP neufs, VERIFIED = test différentiel). Verdict officiel de cette confirmation : INCONCLUSIVE.
Un seul seed, MBPP seul ; les intervalles de Wilson sont larges ; ces comparaisons de configurations sont faites **après** avoir vu les données : elles guident un test pré-enregistré, elles ne le remplacent pas.

## 1. Quelle taille ? (échelle GWAYA, test différentiel A)

| Configuration | VERIFIED / 241 | couverture | faux VERIFIED (Wilson 95 %) | vrais VERIFIED | GPU (s) | s par vrai |
|---|---|---|---|---|---|---|
| 1.5b seul | 99 | 41,1 % | 5,1 % [2,2 ; 11,3] | 94 | 920 | 9,8 |
| 3b seul | 134 | 55,6 % | 5,2 % [2,6 ; 10,4] | 127 | 1 159 | 9,1 |
| **7b seul** | 166 | 68,9 % | **4,2 %** [2,1 ; 8,4] | 159 | 2 838 | 17,9 |
| 1.5b -> 3b -> 7b | 185 | 76,8 % | 5,4 % [3,0 ; 9,7] | 175 | 3 309 | 18,9 |
| **3b -> 7b** | 181 | 75,1 % | 5,0 % [2,6 ; 9,2] | 172 | 2 841 | 16,5 |

Lecture :
- **Le 1.5b apporte peu** : l'ajouter devant 3b -> 7b donne 4 VERIFIED de plus (3 vrais) pour 16 % de GPU en plus. Le 1.5b était aussi le seul niveau INCONCLUSIVE.
- **3b -> 7b** couvre 15 problèmes de plus que le 7b seul (13 vrais de plus) pour le même temps de GPU (2 841 s contre 2 838 s), avec un taux de faux comparable.
- **Le 7b seul** a le taux de faux le plus bas (4,2 %), au prix d'une couverture plus faible.
- **Proposition** : échelle **3b -> 7b** par défaut, 7b seul pour les usages où la fausse validation coûte cher. Abandonner le 1.5b dans la pile open-weights.
- **Licence** : à vérifier avant toute publication (de mémoire, le 3B de Qwen2.5-Coder n'a pas la licence Apache-2.0 des 1.5B/7B/14B ; non vérifié ici). Cela renforce l'intérêt de **7b seul** ou d'un étage 7b -> 14b.

## 2. Au-delà de 7B : 14B ?
- Installés localement : `deepseek-r1:14b` (raisonnement, lent) et `gpt-oss:20b` (13 Go : ne tient pas avec le plancher de 4 300 MiB). `qwen2.5-coder:14b` n'est pas installé.
- Faisabilité estimée (non mesurée) : 14B en Q4_K_M (~9 Go de poids) avec un contexte de 4 096 laisse environ 4,5 à 5 GiB libres sur les 15,3 GiB : juste au-dessus du plancher. À mesurer avant tout run.
- Proposition : télécharger le modèle (disque 2), mesurer la VRAM, puis un **essai pré-enregistré** sur un jeu de développement : échelles 7b et 7b -> 14b, même juge A, mêmes garde-fous. Critère : meilleure couverture à faux VERIFIED non supérieurs, avec VERIFIED >= 100 par configuration.

## 3. Confirmation GWAYA v3 (prochaine)
- Nouvelle échelle (3b -> 7b ou 7b -> 14b), juge A partout, plancher de 100 VERIFIED respecté d'emblée (le 1.5b n'est plus un étage).
- **Nouveau jeu de problèmes** : MBPP est épuisé. Candidats : HumanEval (sans test visible : à dériver), MBPP+/HumanEval+ s'ils sont téléchargeables, ou des tâches internes avec oracle. À pré-enregistrer avant le run.
- Garde-fous inchangés (7,5 % / 5,5 % de faux VERIFIED ; non-régression à -1 point).

## 4. E7b-2 à l'échelle prévue (100M tokens)
Pré-enregistrement en cours (agent) : question principale = le prior appris bat-il la profondeur fixe sous partage terminal du cache, à 100M tokens ? À estimer : ~2,8 h par run A ou B, ~1,5 h par run C (mesures d'E7b-1). Dossier de décision : le gain mémoire de 3x est acquis pour A et B (pas spécifique au prior) ; la question ouverte est la perplexité de A contre B et contre C.

## 5. Nouvelle version proposée de la pile (v0.2, "Stage-0 sûr")
1. Passerelle : échelle **3b -> 7b**, juge **différentiel** activé par défaut (désactivable), routeur JX-H4 en information, aucun adaptateur sans bénéfice mesuré.
2. Mémoire : partage terminal du cache comme **option** de mémoire pour les modèles en boucle, pas comme argument pour le prior appris.
3. Fiche du modèle : taux de faux VERIFIED mesurés (5 %), « VERIFIED n'est pas correct », limites ci-dessus.
4. X³/X⁴ : inchangés (Stage 0) tant que X3-0 et G0'' ne sont pas passés.

## 6. Ordre des prochains jours (GPU)
| Quand | Quoi |
|---|---|
| nuit du 21 au 22 | balayage DPO v3 (quantum puis Bio) |
| 22 déc. 07:00 -> environ 14:30 | baseline X3-0 |
| 22 déc. après-midi | G0'' (CPU), X3-2 si les portes passent |
| soir du 22 | téléchargement et mesure du 14B ; essai de développement 7b contre 7b -> 14b |
| 23 déc. | confirmation GWAYA v3 si le jeu de problèmes est prêt ; E7b-2 (12 h de T4) dans la fenêtre restante |

## 7. Modèles Qwen plus récents : ce qui existe et ce qui tient (relevé du 21 décembre 2026, bibliothèque Ollama)

Relevé fait sur les pages publiques d'Ollama ; les capacités annoncées ne sont pas mesurées ici. Contrainte de la machine : T4 de 15,3 Go avec un plancher de 4,3 Go libres, soit environ **10,5 Go** pour le modèle et son cache ; 29 Go de RAM hôte (22 Go disponibles).

| Modèle | Tailles disponibles (poids Ollama) | Licence relevée | Tient sur le T4 ? |
|---|---|---|---|
| `qwen4` | 35B-A3B (MoE, 3 B actifs) : 37 Go par défaut ; étiquette `q4_K_M` existe | Apache 2.0 | **non** tel quel ; un essai avec experts en RAM serait lent |
| `qwen3.8` | 27B seulement : 18-19 Go | non relevée | **non** |
| `qwen3.8-flash-next` | 125B (MLX, 105 Go), aperçu expérimental de l'architecture de Qwen4 | Qwen Community License 1.0 | non |
| `qwen3.6` | 27B : 18 Go | non relevée | non |
| `qwen3.5` | 0,8B, 2B, 4B (3,3 Go), « latest » 6,6 Go, 27B (17 Go), 35B (22 Go), 122B | non relevée | **oui** pour 0,8B à « latest » (6,6 Go) |
| `qwen3` | 4B, 8B (5,2 Go), **14B (9,3 Go)**, 30B-A3B (19 Go), 32B | non relevée | **oui** jusqu'à 14B ; la fenêtre de 14B est de 40K |
| `qwen3-coder` | 30B-A3B (19 Go), 480B | non relevée | non (experts en RAM) |
| `qwen2.5-coder:14b` | 14B (9 Go) | Apache 2.0 (à reverifier) | **oui**, téléchargé le 21 décembre ; VRAM à mesurer |

Conséquences :
1. **Il n'existe pas de Qwen 3.8 ou Qwen 4 de petite taille** : les plus récents sont trop gros pour ce T4 sous le plancher de VRAM. Ils ne peuvent pas entrer dans l'échelle actuelle.
2. **Ce qu'on peut tester aujourd'hui** (dense, tient) : `qwen2.5-coder:14b` et `qwen3:14b` ou `qwen3.5` (« latest ») comme étages au-dessus du 7B, avec le même juge A et les mêmes garde-fous.
3. **Pour viser Qwen 3.8 (27B) ou Qwen 4 (35B-A3B)** : une session **Spot avec un GPU de 24 Go** (par exemple L4, quelques heures), sous le budget mensuel de 150 USD, est la voie réaliste. Plan : même banc d'évaluation, mêmes seuils, comparaison à `qwen2.5-coder:7b` et `14b`. **Création d'une VM = décision du propriétaire** ; je prépare le plan et le coût estimé, je ne la crée pas.
4. **Avant tout** : vérifier la licence de chaque modèle choisi (la page Ollama ne l'affiche pas toujours) et son comportement en mode « thinking » (les générations longues changent le coût GPU).
5. **Prochaine mesure à faire** : VRAM et vitesse de `qwen2.5-coder:14b` à 4 096 de contexte, dès que le T4 est libre (après la baseline X3-0, le 22 décembre vers 14:30).

## 8. Mise à jour du 22 décembre (matin)

Le texte ci-dessus n'est pas modifié ; cette section le complète et corrige deux points.

**Décisions du propriétaire depuis la rédaction.** `qwen2.5-coder:14b` : oui. E7b-2 : modèle 120M, plan séquentiel, δ = 0,02
(`docs/E7B2_PLANNED_SCALE_PREREGISTRATION.md`, Amendement 1). X3-2 : autorisé après la baseline X3-0. Seuils modestes pour la suite
et gain jugé sur l'ensemble du système (`docs/PLAN_2026-12-21.md`, mise à jour du 22).

**Conséquence pour la section 3.** Proposition : un seul garde-fou de 7,5 % de faux VERIFIED pour toutes les configurations, au lieu de
7,5 % / 5,5 %. À fixer dans la pré-inscription de la confirmation v3, avant le run.

**Corrections de la section 7 (relevé du registre Ollama le 22 décembre).**

| Modèle | Taille | Licence | Sur la T4 (environ 10 Go utilisables sous le plancher de 4 300 MiB) |
|---|---|---|---|
| `qwen4:35b-a3b` | 37 Go, y compris pour l'étiquette `q4_K_M` | Apache 2.0 | **non** : dépasse aussi la mémoire de la machine (29 Go de RAM) |
| `qwen3.8:27b` | 17 Go (27,3 milliards de paramètres, Q4_K_M, contexte 262 144, vision, outils, raisonnement) | **Apache 2.0** (lue sur la fiche du modèle) | seulement avec une partie des couches sur le processeur ; **téléchargé, non mesuré** |
| `qwen2.5-coder:14b` | 9,0 Go | Apache 2.0 (lue sur la fiche du modèle) | estimation : juste au-dessus du plancher ; **téléchargé, non mesuré** |

**Mesure programmée.** `agora_control/verified_runs/qwen_measure_20261222/` : mémoire GPU, mémoire vive et tokens par seconde pour le
14B et le 27B, 45 minutes au plus, après X3-2. Le premier essai de chaque modèle charge peu de couches ; le second est calculé à
partir du premier avec 700 MiB de marge ; le 27B n'est chargé que si le 14B a montré que la limite de couches est respectée. Ce n'est
pas une mesure de qualité.

**Session Spot avec un GPU de 24 Go (point 3 de la section 7).** Non retenue pour l'instant : la consigne est « si la T4 le permet ».
Aucune VM n'est créée.

