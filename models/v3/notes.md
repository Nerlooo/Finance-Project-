# v3 — PPO, aversion au stock réglée, marchés variés

**Ce qui change par rapport à v2 :** algorithme PPO (Stable-Baselines3) et **randomisation du domaine** :
à chaque épisode d'entraînement, σ est tiré dans [0,5 ; 2] USDT/√s et k dans [0,6 ; 1,6] /USDT (log-uniforme).
φ est choisi parmi {2, 5, 10}. Mêmes 10 actions, même état (5 variables).

**Hypothèse :** un bot entraîné sur des marchés variés est plus robuste quand la volatilité et la liquidité changent.

## Changement dans l'environnement (nécessaire à v3, sans effet sur v1 et v2)

La volatilité de l'état était normalisée par le σ du simulateur. Avec un σ tiré à chaque épisode,
l'agent n'aurait jamais vu qu'un marché est agité (vol_rel ≈ 0 en permanence). Elle est désormais
normalisée par `sigma_ref`, le σ de référence (1,0), fixe. Sans randomisation, rien ne change :
`models/aleatoire/` et `models/v1/` se recalculent à l'identique.

## Réglages retenus (config.yaml)

| Paramètre | Valeur | Pourquoi |
|---|---|---|
| φ | **10** | meilleur Sharpe de validation (marchés variés) : φ = 2 → 1,49 ; φ = 5 → 2,70 ; φ = 10 → 3,74 |
| Normalisation de la récompense | `VecNormalize` (récompense seule) | seul réglage qui aide PPO (voir essais) |
| Environnements parallèles | 4 × 1 024 pas par mise à jour | |
| lr, epochs, batch | 3e-4, 10, 256 | valeurs usuelles de PPO |
| γ, λ (GAE) | 0,9 ; 0,95 | même horizon que v1 et v2 |
| Entropie | 0,01 | |
| Pas d'entraînement | 300 000 par graine (0, 1, 2) | |
| Choix du modèle | meilleur point de validation (30 graines, marchés variés) | même protocole que v2 |

Essais de réglage (φ = 5, 150 000 pas, graine 0, Sharpe sur 100 graines de validation en marchés variés) :

| Essai | Sharpe | Stock moyen |
|---|---|---|
| Réglages par défaut | 1,73 | 0,0092 |
| a : entropie 0 | 1,55 | 0,0105 |
| **b : récompense normalisée (retenu)** | **2,70** | **0,0066** |
| c : a + b | 2,30 | 0,0096 |
| d : b + mises à jour 4 × 256 pas | 2,73 | 0,0062 |
| e : d + lr 1e-3 | 2,20 | 0,0072 |
| f : d + entropie 0,001 | 2,52 | 0,0060 |
| g : d + γ = 0,5 | 2,64 | 0,0070 |
| h : g + λ = 0,8 | 1,88 | 0,0085 |

d est à égalité avec b ; b est gardé, plus simple. Repères sur les mêmes graines de validation :
v1 5,79 ; v2 4,35 ; règle « long → (3,1), court → (1,3), sinon (2,2) » 4,57 ; aléatoire 1,96.

## Résultats sur les 100 graines de test

Deux conditions : **référence** (σ = 1, k = 1 ; récompense calculée avec φ = 5 pour toutes les versions,
donc comparable) et **marchés variés** (σ et k tirés par graine de test, identiques pour toutes les versions).

| | PnL réf. (USDT) | Sharpe réf. | \|q\| moyen réf. | PnL variés | Sharpe variés |
|---|---|---|---|---|---|
| Aléatoire | 0,512 | 1,80 | 0,0084 | 0,501 | 2,08 |
| v1 Q-learning | 0,609 | 5,91 | 0,0026 | 0,633 | 6,21 |
| v2 DQN | 0,600 | 4,84 | 0,0032 | 0,608 | 5,00 |
| **v3 PPO (graine 2, retenue)** | 0,594 [0,574 ; 0,614] | **6,08** | **0,0024** | 0,621 | **6,39** |
| v3b PPO continu | 0,622 [0,601 ; 0,643] | 5,82 | 0,0027 | 0,636 | 6,41 |

Dispersion entre graines d'entraînement (v3, φ = 10) : Sharpe réf. **5,00 ± 1,03** (graines 0, 1, 2 :
4,02 ; 4,90 ; 6,08), marchés variés 5,07 ± 1,15. Pour mémoire, v1 : 6,22 ± 0,60 ; v2 : 4,15 ± 1,05.

Graphique : `robustesse.png`. Balayage de φ : `phi_sweep.png`. Courbes : `learning_curve.png`.

## Lecture

- **La version retenue de v3 a le meilleur Sharpe et le plus petit stock** dans les deux conditions,
  mais l'écart avec v1 est faible (6,08 contre 5,91) et **en moyenne sur 3 graines, v3 reste sous v1**.
  PPO dépend beaucoup de sa graine : une graine sur trois atteint le niveau de v1.
- **φ = 10** : plus d'aversion au stock aide PPO à le maîtriser ; avec φ = 2, le bot porte un gros stock
  et le Sharpe s'effondre.
- **Robustesse** : toutes les versions qui gèrent leur stock gardent leur niveau sur les marchés variés.
  Le Sharpe y est même un peu plus élevé pour tous, car la moyenne sur des marchés plus calmes et plus
  agités favorise les marchés calmes (le Sharpe varie comme 1/σ). La randomisation n'a pas dégradé v3,
  mais elle ne lui donne pas non plus un avantage net sur v1, dont la politique simple (décaler selon le
  stock) est déjà robuste.
- **Carte de politique** (`policy_map.png`) : v3 ne cote jamais symétrique ; il décale toujours ses prix
  selon le signe du stock (long → (2,1) ou (3,2), court → (1,3) ou (2,3)) et la frontière se déplace avec le
  temps restant. C'est la logique du prix de réservation d'Avellaneda-Stoikov, plus nette que pour v1 et v2.

## Limites

- Simulateur provisoire (`sim/stub.py`), frais 0, signaux de microstructure sans information.
- 300 000 pas : la courbe de v3b monte encore en fin d'entraînement.
- Sensibilité à la graine : à présenter avec la moyenne ± écart type, pas seulement la version retenue.

## Relecture (Quentin, 11 décembre, P3-02 étape 5)

- Configuration relue (`config.yaml`) : cohérente avec les notes (φ = 10, récompense normalisée, 4 × 1 024 pas,
  marchés variés σ ∈ [0,5 ; 2], k ∈ [0,6 ; 1,6]). v3 et v3b se réévaluent à l'identique depuis les modèles rangés.
- **Choix de φ** : critère correct. Les récompenses du balayage ne sont pas comparables entre elles (chacune
  est calculée avec son propre φ) ; prendre le Sharpe comme critère, comme ici, est le bon choix.
- **Mais le balayage n'a qu'une graine par φ**, alors que l'écart type du Sharpe entre graines est de 1,03.
  L'écart entre φ = 5 (2,70) et φ = 10 (3,74) est du même ordre : φ = 10 est un choix raisonnable, pas un
  résultat établi. À dire ainsi à l'oral, ou refaire le balayage sur 3 graines si le temps le permet.
- **Courbes** (`learning_curve.png`) : très bruitées et non monotones (graine 0 tombe à −1,6 à 225 000 pas,
  graine 1 atteint son meilleur point au dernier pas). Le choix du meilleur point de validation est donc
  indispensable, et 300 000 pas ne suffisent pas à la graine 1 pour se stabiliser.
- Garder la meilleure des 3 graines puis la mesurer sur le test est un peu optimiste ; les notes donnent
  bien la moyenne sur 3 graines (5,00 ± 1,03), c'est elle qu'il faut citer en premier.
- **Trouvé par P3-03 (chute de 1 %)** : **v3b est en moyenne à découvert** (−0,0015 BTC de stock signé moyen sur
  les graines de test), v3 non (−0,0001). Même remarque que pour v2 : pari directionnel caché, sans effet sur
  l'espérance dans un marché sans tendance mais visible dès qu'un choc arrive (`notebooks/03_robustesse.ipynb`).
