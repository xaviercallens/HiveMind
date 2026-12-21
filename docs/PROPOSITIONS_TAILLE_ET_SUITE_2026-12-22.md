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
