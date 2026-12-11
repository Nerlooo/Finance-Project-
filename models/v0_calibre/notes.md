# v0 — Les références à battre (marché calibré, P1-01)

Mêmes politiques que `models/v0/notes.md`, sur `MarketSim` calibré sur la session Binance du
6 décembre 2026 (σ = 10,96 USDT/√s, k = 0,1419 /USDT, pas de grille 3,5 USDT), φ d'évaluation = 45.
**γ = 3,2·10⁻⁵** /USDT par ordre (meilleure récompense de validation, `gamma_validation.png`).

## Résultats sur les 100 graines de test

| | PnL moyen (USDT) | IC 95 % | Écart type | Sharpe | \|q\| moyen | \|q\| max moyen | Drawdown moyen | Récompense |
|---|---|---|---|---|---|---|---|---|
| Aléatoire (contrôle) | 3,769 | [3,057 ; 4,470] | | 1,27 | 0,0086 | 0,0183 | | −1,136 |
| Naïf ±1 | 3,239 | [2,581 ; 3,904] | 3,379 | 1,00 | 0,0089 | 0,0189 | 3,305 | −1,830 |
| Naïf ±2 | 4,705 | [4,017 ; 5,391] | 3,575 | 1,42 | 0,0090 | 0,0187 | 3,128 | −0,527 |
| **Avellaneda-Stoikov** | 4,350 | [4,210 ; 4,491] | **0,716** | **6,00** | **0,0015** | **0,0083** | **0,451** | **4,140** |

## Lecture

- Même hiérarchie que sur le simulateur provisoire, avec un marché onze fois plus volatil : les cotations
  fixes ont un Sharpe de 1 à 1,4, Avellaneda-Stoikov de 6.
- **C'est la référence que les versions réentraînées sur le marché calibré (`v1-calibre`, …) devront battre.**
  Le marché calibré reste un mouvement brownien : la formule y garde l'avantage de ses hypothèses.
