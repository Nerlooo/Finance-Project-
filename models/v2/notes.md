# v2 — DQN sur l'état continu (Stable-Baselines3)

**Ce qui change par rapport à v1 :** l'état n'est plus discrétisé. Un réseau 64×64 reçoit les 5 variables
continues (stock, temps restant, volatilité récente, déséquilibre du flux, tendance courte) et choisit
parmi les mêmes 10 actions.

**Hypothèse :** les signaux de microstructure (déséquilibre, tendance) et un état continu améliorent le Sharpe.

## Réglages retenus (config.yaml)

| Paramètre | Valeur | Pourquoi |
|---|---|---|
| Pas d'entraînement | 300 000 par graine, graines 0, 1, 2 | fiche P3-01 |
| Taux d'apprentissage | 3e-4 constant | le plus stable des essais (voir ci-dessous) |
| Tampon de rejeu | 100 000 transitions | |
| Réseau | 64 × 64 | 128 × 128 s'effondrait en fin d'entraînement |
| γ | 0,9 | même horizon que v1 |
| Exploration | ε de 1 à 0,02 sur 30 % des pas | |
| Mise à jour du réseau cible | tous les 2 000 pas | |
| Mise à l'échelle de la récompense | × 1 000, entraînement seulement | récompense par pas ≈ 5e-4 USDT, trop petite pour le réseau ; l'évaluation reste en USDT |
| Choix du modèle | meilleur point de validation (30 graines, tous les 25 000 pas) | voir « Instabilité » |

Essais de réglage, 150 000 pas, graine 0, récompense sur les 100 graines de validation :

| Essai | Récompense | Sharpe | Courbe |
|---|---|---|---|
| **A : lr 3e-4 (retenu)** | 0,475 | 5,65 | la plus stable |
| B : lr 1e-4 | 0,495 | 4,67 | instable |
| C : tampon 50 000, exploration 15 % | 0,471 | 4,66 | instable au début |
| D : lr 1e-3 | 0,444 | 3,63 | instable |
| E : réseau 128 × 128 | 0,098 | 2,35 | effondrement |
| F : lr 3e-4 → 3e-5 | 0,323 | 3,94 | apprend trop lentement |
| G : F + réseau cible tous les 5 000 pas | 0,465 | 4,10 | moyen |

## Instabilité et choix du modèle

Les trois graines atteignent 0,38 à 0,44 de récompense de validation, puis se dégradent
(`learning_curve.png`). Cause : la variation de valeur du stock d'un pas à l'autre (q × mouvement du prix)
est environ 10 fois plus grande que le gain moyen ; le réseau sur-réagit à ce bruit.
Sans correction, deux graines sur trois finissaient avec un stock 3 à 4 fois plus gros et une
récompense négative. On garde donc, pour chaque graine, le **meilleur point selon la validation**
(pas 300 000, 150 000 et 225 000). Le test (graines 10000–10099) n'intervient jamais dans ce choix.
La version rangée à la racine de `models/v2/` est la graine 0, meilleure en validation.

## Résultats sur les 100 graines de test

| | PnL moyen (USDT) | Sharpe | \|q\| moyen (BTC) | \|q\| max moyen | Récompense |
|---|---|---|---|---|---|
| Aléatoire | 0,512 | 1,80 | 0,0084 | 0,0183 | −0,009 |
| v1, 3 graines | 0,609 ± 0,003 | **6,22 ± 0,60** | **0,0025 ± 0,0002** | 0,0088 ± 0,0015 | **0,557 ± 0,010** |
| v2, 3 graines | 0,600 ± 0,040 | 4,15 ± 1,05 | 0,0041 ± 0,0010 | 0,0133 ± 0,0015 | 0,450 ± 0,083 |
| v2 retenu (graine 0) | 0,600 [0,575 ; 0,626] | 4,84 | 0,0032 | 0,0115 | 0,507 |

(± = écart type entre les 3 graines d'entraînement ; v1 réentraîné sur les graines 1 et 2 pour cette comparaison,
voir `models/v1/seeds_summary.json`.)

## Lecture

- **v2 ne bat pas v1** : même PnL, mais Sharpe plus faible, plus de stock et 8 fois plus d'écart entre graines.
- Explication : dans le simulateur provisoire, le déséquilibre et la tendance sont **du bruit par construction**
  (mouvement brownien, flux tiré au hasard). Les deux variables ajoutées n'apportent aucune information ;
  le réseau doit apprendre à les ignorer, ce qui ajoute de la variance. La table de v1, avec ses 30 cases,
  moyenne mieux le bruit de la récompense.
- La carte de politique (`policy_map.png`) est pourtant plus fine que celle de v1 : frontière continue
  long → vente serrée, court → achat serré, qui se déplace avec le temps restant. La logique
  d'Avellaneda-Stoikov est retrouvée.
- L'hypothèse de v2 ne pourra être testée qu'avec des signaux informatifs : rejeu d'une journée réelle
  (P1-02) où le déséquilibre et la tendance prédisent le prix.

## Limites

- Simulateur provisoire (`sim/stub.py`), frais 0.
- Validation sur 30 graines pour choisir le point retenu : un peu de biais de sélection, sans effet sur le test.

## Relecture (Quentin, 11 décembre, P3-01 étape 5)

- Chiffres recalculés depuis `seed0/`, `seed1/`, `seed2/metrics.json` : moyennes et écarts types (écart type
  d'échantillon, n − 1) de `seeds_summary.json` exacts. Le modèle rangé à la racine se réévalue à l'identique
  (PnL 0,6003, Sharpe 4,84).
- **Le gain sur v1 ne tient sur aucune graine**, pas seulement en moyenne : graine par graine, Sharpe v2
  4,84 / 2,95 / 4,66 contre v1 5,91 / 6,91 / 5,85, et stock max plus gros sur les trois graines. La conclusion
  « v2 ne bat pas v1 » est donc solide.
- Le choix du point retenu se fait sur la validation, jamais sur le test : vérifié dans `train_v2.py`.
- Les journaux TensorBoard (`runs/`) prévus par la fiche ne sont pas dans le dépôt ; les courbes de
  validation de `learning_curve.png` les remplacent, ce qui suffit pour l'oral.
- **Trouvé par P3-03 (chute de 1 %)** : v2 est **en moyenne à découvert**, −0,0017 BTC de stock signé moyen sur
  les 100 graines de test (v1 : −0,0002). Pari directionnel caché : la chute lui « rapporte » +1,9 USDT en moyenne,
  une hausse de 1 % lui coûterait autant. Voir `notebooks/03_robustesse.ipynb`, section 2.
