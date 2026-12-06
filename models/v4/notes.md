# v4 — PPO entraîné avec sélection adverse et flux d'ordres informatif

**Ce qui change par rapport à v3 :** une seule chose, le simulateur d'entraînement (`sim/adverse.py`).
Mêmes réglages PPO, φ = 10, marchés variés, mêmes 10 actions, même état.

**Pourquoi :** la session réelle (`sessions/20261206-162923_v3/`) a montré que l'ancien simulateur apprenait
une leçon fausse. Une exécution y arrivait au hasard (+1,03 USDT/BTC pour v3), alors que sur Binance on est
exécuté parce que le prix traverse la cotation (−1,67 USDT/BTC pour v3).

## Le simulateur adverse

1. **Flux d'ordres persistant** x_t (AR(1), ρ = 0,8) ; l'état voit imbalance = tanh(x_t).
2. **Le prix dérive dans le sens du flux** : ΔS = σ√dt·(β·x_t + √(1−β²)·Z), β = 0,4 ; chemin simulé en 10 sous-pas.
3. **Deux sources d'exécution** : traversée du chemin (sélection adverse) + flux innocent aléatoire (A_u = 0,5).

Réalisme vérifié sur la session Binance : le déséquilibre au meilleur prix annonce le mouvement de la
seconde suivante (corrélation +0,24 ; +0,15 à 3 s ; +0,10 à 5 s). Dans le simulateur : +0,3 à +0,4.

## Résultats sur les 100 graines de test

| | Sharpe, ancien simulateur | Sharpe, adverse | Sharpe, adverse + marchés variés | PnL adverse (USDT) | \|q\| moyen adverse |
|---|---|---|---|---|---|
| Aléatoire | 1,80 | 0,15 | – | −0,017 | 0,0086 |
| v1 | 5,91 | 0,27 | – | +0,014 | 0,0027 |
| v2 | 4,84 | 0,04 | – | −0,025 | 0,0037 |
| v3 | **6,08** | 0,93 | 2,01 | +0,092 | 0,0030 |
| Règle « flux » écrite à la main | 3,23 | 3,23 | 3,11 | +0,517 | 0,0044 |
| **v4 (graine 2, retenue)** | 4,15 | **3,49** | **3,54** | **+0,523** | 0,0038 |

v4 sur 3 graines (adverse) : Sharpe **2,84 ± 0,62**, PnL 0,479 ± 0,044 USDT. Figure : `comparaison.png`.

## Sur la session réelle Binance (rejeu, mêmes 10 minutes)

| | PnL (USDT) | Gain par exécution (USDT/BTC) | PnL du stock | \|q\| moyen |
|---|---|---|---|---|
| v3 | −0,21 | −1,67 | −0,08 | 0,0022 |
| **v4** | **+0,86** | **−0,77** | +0,94 | 0,0039 |
| symétrique (2,2) | +2,39 | −0,79 | +2,47 | 0,0131 |

- v4 **divise par deux la perte par exécution** de v3 sur le vrai marché : il a appris à s'écarter du côté
  où le flux pousse. Son décalage suit le déséquilibre du carnet (corrélation −0,88 ; v3 : −0,40).
- Mais son gain par exécution reste négatif, et son PnL positif vient surtout du stock (vendeur pendant une
  baisse de 70 USDT). Une session de 10 minutes ne prouve pas que v4 gagne en réel.

## Lecture

- **Le simulateur décide de ce que le bot apprend.** Les bots entraînés sans sélection adverse (v1 à v3)
  s'effondrent dès qu'elle existe (Sharpe ÷ 6 à ÷ 100). v4, entraîné avec, garde un Sharpe de 3,5.
- Contrepartie : dans l'ancien simulateur, v4 fait moins bien que v3 (4,15 contre 6,08). Il est plus prudent,
  ce qui coûte quand le marché est « gentil ».
- **Carte de politique** (`policy_map.png`, stock × flux) : frontière en diagonale. v4 combine stock et flux :
  flux acheteur → prix d'achat serré (il s'attend à une hausse), flux vendeur → prix de vente serré.
  C'est un prix de réservation à la Avellaneda-Stoikov, corrigé du flux d'ordres.
- La règle écrite à la main qui lit le flux fait presque aussi bien : l'apport de l'apprentissage est de
  trouver seul la bonne combinaison stock × flux et de l'adapter aux marchés variés.

## Limites

- Paramètres du simulateur adverse (ρ, β, A_u) choisis, pas calibrés : à estimer sur des données réelles
  (corrélation flux → prix mesurée : +0,24 à 1 s).
- Pas de file d'attente ni de latence ; décision toutes les secondes.
- Une seule session réelle pour juger le passage au vrai marché.
