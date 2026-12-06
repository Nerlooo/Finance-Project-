# v3b — PPO à actions continues

**Ce qui change par rapport à v3 :** une seule chose, l'espace d'actions. Au lieu de 10 actions discrètes,
l'agent choisit deux nombres a_bid, a_ask dans [-1, 1] ; le niveau de cotation est 2 + a, donc continu
dans [1, 3] (décalage = niveau × 0,5 USDT). Il n'y a pas d'action « ne pas coter ».
Même φ (10), même randomisation, mêmes réglages PPO, graine 0, 300 000 pas.

**Hypothèse :** des décalages continus permettent d'ajuster les prix plus finement que la grille 1/2/3.

## Résultats sur les 100 graines de test

| | PnL réf. (USDT) | IC 95 % | Sharpe réf. | \|q\| moyen | Sharpe marchés variés |
|---|---|---|---|---|---|
| v3 (discret, retenu) | 0,594 | [0,574 ; 0,614] | 6,08 | 0,0024 | 6,39 |
| **v3b (continu)** | **0,622** | **[0,601 ; 0,643]** | 5,82 | 0,0027 | **6,41** |
| v1 | 0,609 | [0,588 ; 0,630] | 5,91 | 0,0026 | 6,21 |

## Lecture

- v3b a **le meilleur PnL de toutes les versions** et le meilleur Sharpe sur les marchés variés (à égalité avec v3).
- Sa courbe de validation (`learning_curve.png`) **monte encore à 300 000 pas** : contrairement aux autres
  versions, il n'a pas fini d'apprendre. C'est la piste la plus prometteuse pour une suite (v4).
- Une seule graine : résultat à confirmer sur 3 graines.
