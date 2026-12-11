# Spécification du MDP — bot de tenue de marché (P0-05)

Rédigée par le fil A (Quentin), à partir des décisions D1 à D9 de `docs/etat_du_projet.md` et du code
de `src/finance_project/env/mm_env.py` (P1-03). Ce document décrit ce que le code fait : en cas d'écart,
c'est le code qui fait foi et ce document qui doit être corrigé.

Sources : Avellaneda et Stoikov (2008) pour le marché simulé ; Spooner et al. (2018) pour l'état, les
actions et la règle de la limite de stock ; Guéant, Lehalle et Fernandez-Tapia (2013) pour la limite.

## 1. Conventions et unités

| Grandeur | Symbole | Unité | Valeur | Où |
|---|---|---|---|---|
| Pas de décision | dt | s | 1 | `configs/market.yaml` |
| Durée d'un épisode | T | pas | 1 000 (16 min 40 s) | `MarketMakingEnv(T=...)` |
| Taille d'un ordre | size | BTC | 0,001 | `configs/market.yaml` |
| Stock | q | BTC | borné à [−0,02 ; +0,02] (20 ordres) | `q_max` |
| Prix moyen | s_t | USDT | mouvement brownien calibré, ou série réelle rejouée | `MarketSim` |
| Pas de la grille de cotation | tick | USDT | 3,5 (≈ 1/(2k), D7) | `configs/market.yaml` |
| Volatilité du mid | σ | USDT/√s | 10,96 | `configs/market.yaml` |
| Intensité d'exécution | A, k | 1/s, 1/USDT | 1,054 ; 0,1419 | `configs/market.yaml` |
| Frais maker | fee | fraction du montant | 0 (D6) ; 0,0002 en stress | `configs/market.yaml` |
| Aversion au stock | φ | USDT/BTC²/pas | 45 sur le marché calibré ; 5 sur le simulateur provisoire | clé `phi` |

Les valeurs de marché viennent de la calibration P1-01 (`notebooks/01_calibration.ipynb`). Le simulateur
provisoire `sim/stub.py` garde ses propres valeurs (σ = 1, A = 1, k = 1, tick = 0,5, φ = 5) : c'est sur lui
que v1 à v4 ont été entraînés.

Le compte part de cash = 0 et q = 0 à chaque épisode. Le capital fictif de 10 000 USDT n'existe que dans
la simulation en direct (P4-04) : avec q borné à 0,02 BTC, il ne contraint jamais le bot.

## 2. L'état — `Box(-1, 1, shape=(5,))` (D1)

| # | Nom (`OBS_NAMES`) | Calcul | Plage |
|---|---|---|---|
| 0 | `q_norm` | q / q_max | [−1, 1] |
| 1 | `time_left` | (T − t) / T | [0, 1] |
| 2 | `vol_rel` | tanh(écart type des variations du mid sur 30 pas / (σ_ref·√dt) − 1) | [−1, 1] |
| 3 | `imbalance` | déséquilibre du flux fourni par le simulateur | [−1, 1] |
| 4 | `trend` | tanh((s_t − s_{t−10}) / (σ_ref·√(10·dt))) | [−1, 1] |

σ_ref est la volatilité du simulateur à la création de l'environnement, fixe ensuite (D10) : avec des
marchés variés, l'agent voit ainsi qu'un épisode est plus agité qu'un autre.

- Dans le mouvement brownien, `imbalance` est un bruit et `trend` ne prédit rien : c'est voulu. Ces deux
  variables deviennent informatives en rejeu de données réelles (`MarketSim.replay`) et en direct.
  Mesuré sur la session réelle : corrélation déséquilibre → variation du mid à 1 s = +0,24.
- L'écart du marché n'est pas dans l'état tant que le simulateur est brownien (il y est constant).
- **v1 (Q-learning tabulaire)** discrétise les trois premières variables : stock en 5 classes (bornes
  −0,6 / −0,2 / 0,2 / 0,6 de q/q_max), temps restant en 3 tiers, volatilité en 2 (vol_rel > 0) : 30 états.

## 3. Les actions — `Discrete(10)` (D2)

Les actions 0 à 8 cotent un achat à δ_b = niveau_b × tick sous le mid et une vente à δ_a = niveau_a × tick
au-dessus, avec (niveau_b, niveau_a) ∈ {1, 2, 3}², dans l'ordre `itertools.product((1, 2, 3), (1, 2, 3))` :

| Action | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| (niveau bid, niveau ask) | (1,1) | (1,2) | (1,3) | (2,1) | (2,2) | (2,3) | (3,1) | (3,2) | (3,3) | ne pas coter |

Sur le marché calibré, les niveaux 1, 2, 3 sont à 3,5, 7 et 10,5 USDT du mid ; une cotation y est exécutée
pendant un pas avec une probabilité de 0,47, 0,32 et 0,21.

**v3b (actions continues, D12)** : `Box(-1, 1, (2,))`, niveau = 2 + a ∈ [1, 3], sans action « ne pas coter ».

**Limite de stock (D4)** : si un achat ferait dépasser +q_max, l'environnement retire la cotation d'achat ;
si une vente ferait dépasser −q_max, il retire la cotation de vente. L'agent garde ses 10 actions, sans
pénalité ni fin anticipée. Les côtés retirés sont signalés dans `info` (`bid_blocked`, `ask_blocked`).

## 4. Déroulé d'un pas

1. L'agent observe l'état et choisit une action ; l'environnement applique la limite de stock.
2. Le simulateur tire l'exécution du bid et de l'ask **indépendamment** :
   P(exécution) = 1 − exp(−A·exp(−k·δ)·dt).
3. Achat d'un ordre au prix s_t − δ_b (cash −, q + size) ou vente à s_t + δ_a (cash +, q − size) ;
   les frais (fee × montant) sont retirés du cash.
4. **Puis** le mid bouge : s_{t+1} = s_t + σ·√dt·Z (ou valeur suivante de la série rejouée).
5. Valeur du portefeuille : V_{t+1} = cash + q·s_{t+1}.

## 5. La récompense (D3)

    R_t = (V_t − V_{t−1}) − φ · q_t²

- Les frais sont déjà dans la variation de cash : ils ne sont pas soustraits une seconde fois.
- Pas de coût de liquidation à la fin : le PnL valorise le stock restant au mid (`evaluate`, P1-04).
- **Pourquoi φ = 45 sur le marché calibré.** Sur le simulateur provisoire, φ = 5 faisait représenter à la
  pénalité 88 % du PnL d'une cotation symétrique (2,2). Le marché réel est onze fois plus volatil ; le φ
  qui redonne la même proportion est 46, arrondi à 45 (calcul dans le notebook P1-01, graines de validation).
  Avec φ = 5, la pénalité devenait négligeable et une règle qui gère son stock ne faisait plus mieux que (2,2).
- Pour v2 et v3, la récompense est mise à l'échelle pendant l'entraînement seulement (× 1 000 ou
  `VecNormalize`) ; toutes les métriques du registre restent en USDT.

## 6. Fin d'épisode (D5)

`terminated = True` à t = T, et seulement là (`truncated` toujours faux). Le temps restant est dans l'état :
c'est une vraie fin. Tous les épisodes ont la même durée, les métriques sont comparables.

## 7. Exemple chiffré d'un pas (marché calibré)

Mid s_t = 46 768,26 USDT, tick = 3,5 USDT, φ = 45, départ cash = 0, q = 0, V_t = 0.

1. Action 1 = (1, 2) : achat à 46 768,26 − 3,5 = 46 764,76 ; vente à 46 768,26 + 7 = 46 775,26.
2. L'achat est exécuté, pas la vente : cash = −0,001 × 46 764,76 = −46,76476 USDT ; q = 0,001 BTC.
3. Le mid monte d'un demi-σ : s_{t+1} = 46 773,74.
4. V_{t+1} = −46,76476 + 0,001 × 46 773,74 = 0,00898 USDT.
   C'est 3,5 USDT d'écart capté (0,0035 USDT) plus 5,48 USDT de hausse sur le stock (0,00548 USDT).
5. R_t = 0,00898 − 45 × 0,001² = 0,00894 USDT.
6. Avec des frais de 0,02 % : frais = 0,0002 × 46,76476 = 0,00935 USDT, donc R_t ≈ −0,0004 USDT.
   Un seul pas de frais efface le gain : c'est la décision D6.

## 8. Correspondance avec la référence v0 (Avellaneda-Stoikov, P2-01)

q = obs[0]·q_max, T − t = obs[1]·T·dt ; r = s − q·γ·σ²·(T − t) ;
demi-écart = ½[γσ²(T − t) + (2/γ)·ln(1 + γ/k)] ; δ_bid = (s − r) + demi-écart, δ_ask = (r − s) + demi-écart ;
niveau = arrondi(δ/tick) borné à [1, 3] ; σ, k, tick lus sur `env.unwrapped.sim`. γ est réglé sur les graines
de validation.

## 9. Ce qui reste ouvert

- Le marché est calibré sur 11 minutes d'un après-midi agité (6 décembre 2026) : à refaire sur une journée
  complète depuis un ordinateur connecté à Binance (dernière section du notebook P1-01).
- Variante de récompense à tester (Spooner et al.) : amortir seulement les gains spéculatifs,
  R_t = Ψ_t − max(0, η·q_t·Δs_t).
