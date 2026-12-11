# v1-calibre — Q-learning réentraîné sur le marché calibré

**Ce qui change par rapport à v1 :** une seule chose, le marché. Même agent, mêmes réglages
(`config.yaml`), même graine d'entraînement, sur `MarketSim` calibré sur la session Binance du
6 décembre (σ = 10,96 USDT/√s, k = 0,1419 /USDT, pas 3,5 USDT, φ = 45).
Commande : `uv run python scripts/train_v1.py --marche calibre` (1 500 épisodes, environ 90 s).

**Hypothèse :** la logique apprise sur le simulateur provisoire (vendre serré quand on est long,
acheter serré quand on est court) doit réapparaître, puisque le marché calibré reste brownien.

## Résultats sur les 100 graines de test (marché calibré)

| | PnL moyen (USDT) | IC 95 % | Sharpe | \|q\| moyen | \|q\| max moyen | Récompense |
|---|---|---|---|---|---|---|
| Aléatoire (contrôle) | 3,769 | [3,057 ; 4,470] | 1,27 | 0,0086 | 0,0183 | −1,136 |
| v0 naïf ±2 | 4,705 | [4,017 ; 5,391] | 1,42 | 0,0090 | 0,0187 | −0,527 |
| v0 Avellaneda-Stoikov | 4,350 | [4,210 ; 4,491] | **6,00** | **0,0015** | **0,0083** | **4,140** |
| **v1-calibre** | 4,186 | [3,879 ; 4,514] | 3,29 | 0,0032 | 0,0110 | 3,356 |

## Lecture

- La courbe d'apprentissage monte puis se stabilise vers 1 000 épisodes, comme sur le provisoire.
- La carte retrouve la logique du prix de réservation : rouge quand le bot est long, bleu quand il est court.
- **Règle de passage (`docs/protocole.md`)** : v1-calibre remplace le naïf ±2 (Sharpe 3,29 contre 1,42,
  stock 2,8 fois plus petit), mais pas Avellaneda-Stoikov (3,29 ≤ 6,00 ; stock max 0,0110 > 1,25 × 0,0083).
  Même conclusion que sur le provisoire : la formule garde l'avantage tant que le marché suit ses hypothèses.
- L'écart avec Avellaneda-Stoikov est plus grand qu'avec le provisoire (Sharpe divisé par 1,8 contre 1,7) :
  avec un marché onze fois plus volatil, les 30 cases de l'état sont trop grossières pour bien doser le stock.

## Limites

- Une seule graine d'entraînement (v1 d'origine en a 3) : à compléter si v1-calibre sert à l'oral.
- Case « très long, début, calme » → (1,2), qui pousse à acheter alors que le bot est déjà très long :
  1,11 % des visites et valeurs Q proches (0,0108 contre 0,0026), même bruit que la case relevée dans v1.
