# v1 — Q-learning tabulaire

**Ce qui change par rapport à la version précédente :** premier agent qui apprend seul.
L'état continu est réduit à 30 cases (stock 5 × temps restant 3 × volatilité 2), une table Q de 30 × 10.

**Hypothèse :** un agent qui ne voit que son stock et le temps restant peut déjà apprendre
à décaler ses prix pour maîtriser son inventaire, comme le prix de réservation d'Avellaneda-Stoikov.

## Réglages retenus (config.yaml)

| Paramètre | Valeur | Pourquoi |
|---|---|---|
| Épisodes | 1 500 × 1 000 pas | la validation est stable sur les 400 derniers |
| α | 0,05 → 0,005 (linéaire) | un α constant faisait osciller la politique |
| γ | 0,9 | avec 0,99, chaque Q somme ~100 pas de bruit de prix ; courbe instable |
| ε | 1 → 0,05 sur 70 % des épisodes | exploration large puis exploitation |
| Graine d'entraînement | 0 (`train_runs[0]`) | épisodes d'entraînement : graines 100000 + i |

Essais avec γ = 0,99, 0,9, 0,5 sur 2 graines d'entraînement : γ = 0,9 est le seul à monter puis se
stabiliser sur les deux (récompense de validation 0,53 et 0,56).

## Résultats sur les 100 graines de test (10000–10099)

| | PnL moyen (USDT) | IC 95 % | Sharpe | \|q\| moyen (BTC) | \|q\| max moyen | Drawdown moyen | Récompense |
|---|---|---|---|---|---|---|---|
| Aléatoire (contrôle) | 0,512 | [0,447 ; 0,574] | 1,80 | 0,0084 | 0,0183 | 0,264 | −0,009 |
| **v1 Q-learning** | **0,609** | **[0,588 ; 0,630]** | **5,91** | **0,0026** | **0,0095** | **0,057** | **0,552** |
| v0 (naïf, A-S) | à venir (P2-01) | | | | | | |

## Lecture

- v1 gagne un peu plus que le hasard, mais surtout **avec trois fois moins de stock** et un Sharpe
  trois fois plus élevé : l'écart type du PnL passe de 0,33 à 0,11 USDT.
- Carte de la politique (`policy_map.png`) : stock long → prix de vente serré (3,1) ou (2,1) ;
  stock court → prix d'achat serré (1,2) ou (1,3) ; stock neutre → symétrique (2,2).
  C'est la logique du prix de réservation d'Avellaneda-Stoikov, retrouvée sans la formule.
- Le bit de volatilité apporte peu : dans le simulateur provisoire, la volatilité est constante.

## Limites

- Résultats obtenus sur le simulateur provisoire (`sim/stub.py`), pas encore sur la calibration réelle.
- Une seule graine d'entraînement pour la version rangée (la deuxième donne un résultat proche).
- Quelques cases rares (< 1 % des visites) ont une action peu fiable : affichées en blanc sur la carte.
