# P3-04 (option) — Exécution optimale d'un gros ordre

**Problème :** vendre 10 BTC (≈ 468 000 USDT) en 10 minutes (20 pas de 30 s). Vendre vite coûte de
l'impact ; vendre lentement laisse le prix bouger. Modèle d'Almgren et Chriss (2000), objectif E[coût] + λ·Var[coût].
Code : `src/finance_project/env/exec_env.py`, `scripts/train_exec.py` ; figure `figures/p3-04_execution.png`.

## Réglages

| Paramètre | Valeur | Origine |
|---|---|---|
| σ | 10,96 USDT/√s | marché calibré (P1-01) |
| prix de départ | 46 768 USDT | marché calibré |
| impact temporaire η | 18,7 USDT par BTC, pour 1 BTC vendu dans le pas | **choisi** : un TWAP paie ≈ 2 bp d'impact temporaire |
| impact permanent γ | 2,5 USDT par BTC vendu | **choisi** |
| aversion au risque λ | 5,2·10⁻⁵ /USDT | **choisi** pour κN ≈ 2 (compromis visible) |

L'impact n'est pas calibré sur nos données (il faudrait des ordres au marché de taille connue) : c'est la limite
principale de cette partie.

**Action de l'agent** : u ∈ [−1, 1], fraction du stock restant vendue = min(1, 4^u / (N − j)) : u = 0 suit le TWAP.
**Récompense** : −(coût d'impact du pas + λσ²τ·stock²)/100, sans le bruit du prix (d'espérance nulle, il
noyait l'apprentissage : premier essai, PPO restait autour du TWAP).
PPO, 200 000 pas, 3 graines ; meilleur point et graine choisis sur les graines de validation 1000–1999.

## Résultats (graines de test 10000–14999, même bruit de prix pour toutes les stratégies)

| Stratégie | Coût moyen (bp) | Écart type (bp) | Objectif E + λVar (USDT) | Écart de coût avec le TWAP, apparié (USDT) |
|---|---|---|---|---|
| Vente immédiate | 39,98 | 0 | 1 870,0 | +1 681 ± 41 |
| TWAP | 4,03 | 31,87 | 327,9 | 0 |
| **Almgren-Chriss** | 4,56 | 25,21 | **302,5** (optimum) | +24,4 ± 10,3 |
| **PPO** (graine 1 retenue) | 4,55 | 25,25 | **302,5** | +24,0 ± 10,3 |
| PPO, 3 graines | 4,54 à 4,55 | 25,25 à 25,31 | 302,5 à 302,6 | |

## Lecture

- **PPO retrouve la solution d'Almgren-Chriss** sans la connaître : même trajectoire (vendre ≈ 1 BTC au premier pas,
  2 fois le rythme du TWAP, puis ralentir), même objectif à 0,1 USDT près, sur les 3 graines.
- Almgren-Chriss (et PPO) paie environ 24 USDT d'impact de plus que le TWAP (≈ 0,5 bp), pour un écart type du coût
  réduit de 21 % (1 177 contre 1 491 USDT). C'est le prix de la réduction du risque fixé par λ.
- Vendre tout d'un coup coûte 40 bp : l'étalement est indispensable.
- La moyenne seule ne suffit pas à comparer : l'écart type du coût (≈ 30 bp) est 6 fois l'écart entre stratégies.
  D'où 5 000 graines de test et la comparaison appariée (même bruit de prix).

## Limites

- Impact linéaire et choisi, pas mesuré ; prix sans tendance ; pas de carnet d'ordres.
- Dans ce modèle la stratégie optimale est fixée à l'avance : l'agent ne peut pas faire mieux qu'Almgren-Chriss,
  il ne peut que la retrouver. Un intérêt réel de l'apprentissage demanderait un impact ou une liquidité qui varient.
