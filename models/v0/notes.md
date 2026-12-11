# v0 — Les références à battre (simulateur provisoire)

**Ce qui change :** rien n'apprend. Trois politiques fixes servent de point de comparaison à toutes les versions.

- **Naïf ±1** : cote toujours (1, 1), action 0. **Naïf ±2** : cote toujours (2, 2), action 4.
- **Avellaneda-Stoikov (2008)** : prix de réservation r = s − q·γ·σ²·τ et écart optimal
  γσ²τ + (2/γ)·ln(1 + γ/k), arrondis à la grille de 1 à 3 niveaux (`agents/baselines.py`).

**Hypothèse :** dans un marché qui suit exactement leurs hypothèses (mid brownien, exécutions
A·exp(−kδ), σ et k connus), les formules d'Avellaneda-Stoikov sont très difficiles à battre.

## Réglages (config.yaml)

| Paramètre | Valeur | Pourquoi |
|---|---|---|
| Unité de stock dans la formule | l'ordre (0,001 BTC) | le modèle suppose une unité échangée par exécution ; en BTC, le terme de stock serait faux d'un facteur 1 000 |
| γ | 0,001 /USDT par ordre | meilleure récompense moyenne parmi 13 valeurs de 10⁻⁶ à 1, graines de validation (`gamma_validation.png`) |
| φ d'évaluation | 5 | celui du simulateur provisoire, comme v1 à v3 |

Au-delà de γ ≈ 0,01, la formule devient une règle tout-ou-rien : (3,3) sans stock, (3,1) dès qu'elle est
longue, (1,3) dès qu'elle est courte. En dessous de 10⁻⁵, elle se confond avec le naïf ±2.

## Résultats sur les 100 graines de test

| | PnL moyen (USDT) | IC 95 % | Écart type | Sharpe | \|q\| moyen | \|q\| max moyen | Drawdown moyen | Récompense |
|---|---|---|---|---|---|---|---|---|
| Naïf ±1 | 0,457 | [0,393 ; 0,520] | 0,332 | 1,54 | 0,0089 | 0,0192 | 0,296 | −0,111 |
| Naïf ±2 | 0,638 | [0,572 ; 0,702] | 0,335 | 2,32 | 0,0082 | 0,0184 | 0,246 | 0,131 |
| **Avellaneda-Stoikov** | 0,580 | [0,569 ; 0,591] | **0,057** | **10,19** | **0,0011** | **0,0071** | **0,028** | **0,565** |
| v1 Q-learning (rappel) | 0,609 | [0,588 ; 0,630] | 0,107 | 5,91 | 0,0026 | 0,0095 | 0,057 | 0,552 |

## Lecture

- Les cotations fixes gagnent de l'écart mais portent un stock au hasard : Sharpe de 1,5 à 2,3.
- Avellaneda-Stoikov gagne un peu moins de PnL que le naïf ±2, mais avec un stock sept fois plus petit
  et un PnL six fois moins dispersé : **meilleur Sharpe et meilleure récompense de toutes les versions**
  sur ce simulateur, v1 à v3b compris (`scripts/compare.py`).
- C'est attendu : ce simulateur EST le modèle d'Avellaneda-Stoikov, et la formule connaît σ et k.
  La question pour l'oral devient : que vaut l'apprentissage quand ces hypothèses tombent ?
  (marché calibré, sélection adverse de v4, données réelles).

## Limites

- La formule est arrondie à 3 niveaux : sa version continue ferait sans doute encore mieux.
- Elle reçoit σ et k exacts du simulateur, un avantage que n'ont pas les agents.

Même travail sur le marché calibré : `models/v0_calibre/notes.md`.
